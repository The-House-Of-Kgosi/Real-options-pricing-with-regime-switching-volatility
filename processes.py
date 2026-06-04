"""
core/processes.py
─────────────────
Two-factor cash-flow dynamics:
  1. Regime-switching (hidden Markov) for expansion / contraction states
  2. Heston-style mean-reverting stochastic volatility

The joint SDE system is:

  dX = μ(s_t) X dt  +  √V · X dW₁          (cash-flow process)
  dV = κ(θ − V) dt  +  σ_v √V dW₂           (variance process)
  Corr(dW₁, dW₂) = ρ
  s_t ∈ {0=expansion, 1=contraction}          (Markov chain)

Numba JIT is applied to all hot paths.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange
from dataclasses import dataclass, field
from typing import Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Parameter containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RegimeParams:
    """Drift and long-run parameters per regime."""
    mu: np.ndarray        # shape (n_regimes,) – risk-neutral drifts
    lambda_: np.ndarray   # shape (n_regimes, n_regimes) – transition rate matrix

    def __post_init__(self):
        self.mu = np.asarray(self.mu, dtype=np.float64)
        self.lambda_ = np.asarray(self.lambda_, dtype=np.float64)
        n = self.mu.shape[0]
        assert self.lambda_.shape == (n, n), "Transition matrix shape mismatch"

    @property
    def n_regimes(self) -> int:
        return self.mu.shape[0]

    @classmethod
    def two_state(cls, mu_exp: float = 0.08, mu_con: float = -0.04,
                  lambda_12: float = 0.3, lambda_21: float = 1.2) -> "RegimeParams":
        """Convenient constructor for a two-state expansion/contraction model."""
        lam = np.array([[-lambda_12, lambda_12],
                        [lambda_21, -lambda_21]])
        return cls(mu=np.array([mu_exp, mu_con]), lambda_=lam)


@dataclass
class HestonParams:
    """Heston stochastic-volatility parameters (regime-independent)."""
    kappa: float = 2.0     # mean-reversion speed
    theta: float = 0.04    # long-run variance
    sigma_v: float = 0.3   # vol-of-vol
    rho: float = -0.6      # cash-flow / variance correlation
    v0: float = 0.04       # initial variance

    def check_feller(self) -> bool:
        """Feller condition: 2κθ > σ_v² ensures V stays positive."""
        return 2 * self.kappa * self.theta > self.sigma_v ** 2


@dataclass
class ModelParams:
    """Consolidated model parameter set."""
    regime: RegimeParams
    heston: HestonParams
    r: float = 0.05        # risk-free rate
    delta: float = 0.02    # convenience yield / dividend

    @classmethod
    def default(cls) -> "ModelParams":
        return cls(
            regime=RegimeParams.two_state(),
            heston=HestonParams(),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Numba-compiled simulation kernel
# ─────────────────────────────────────────────────────────────────────────────

@njit(parallel=True, cache=True)
def _simulate_paths_nb(
    X0: float,
    V0: float,
    s0: int,
    mu: np.ndarray,         # (n_regimes,)
    lam_mat: np.ndarray,    # (n_regimes, n_regimes) – off-diag rates
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
    r: float,
    delta: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns
    -------
    X   : (n_paths, n_steps+1) – discounted cash-flow paths
    V   : (n_paths, n_steps+1) – variance paths
    S   : (n_paths, n_steps+1) – regime paths  (int8)
    """
    dt = T / n_steps
    sqrt_dt = dt ** 0.5
    n_regimes = mu.shape[0]

    X = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    V = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    S = np.empty((n_paths, n_steps + 1), dtype=np.int32)

    # Per-regime transition probabilities over dt  (first-order approximation)
    trans_prob = np.empty((n_regimes, n_regimes), dtype=np.float64)
    for i in range(n_regimes):
        row_sum = 0.0
        for j in range(n_regimes):
            if i != j:
                p = lam_mat[i, j] * dt
                trans_prob[i, j] = p
                row_sum += p
        trans_prob[i, i] = 1.0 - row_sum

    np.random.seed(seed)

    for path in prange(n_paths):
        x = X0
        v = max(V0, 1e-10)
        s = s0

        X[path, 0] = x
        V[path, 0] = v
        S[path, 0] = s

        for t in range(n_steps):
            # Correlated Brownian increments
            z1 = np.random.standard_normal()
            z2 = np.random.standard_normal()
            dW1 = z1 * sqrt_dt
            dW2 = (rho * z1 + (1.0 - rho ** 2) ** 0.5 * z2) * sqrt_dt

            sv = max(v, 0.0) ** 0.5

            # Regime transition (Markov chain step)
            u = np.random.random()
            cum = 0.0
            new_s = s
            for j in range(n_regimes):
                cum += trans_prob[s, j]
                if u < cum:
                    new_s = j
                    break
            s = new_s

            # Cash-flow update (log-Euler)
            drift_x = (mu[s] - delta - 0.5 * v) * dt
            x = x * np.exp(drift_x + sv * dW1)

            # Variance update (full truncation scheme)
            v = v + kappa * (theta - v) * dt + sigma_v * sv * dW2
            v = max(v, 0.0)

            X[path, t + 1] = x
            V[path, t + 1] = v
            S[path, t + 1] = s

    return X, V, S


# ─────────────────────────────────────────────────────────────────────────────
# Python-level simulator wrapper
# ─────────────────────────────────────────────────────────────────────────────

class RegimeSwitchingHestonSimulator:
    """
    Simulates regime-switching Heston paths for real option pricing.
    """

    def __init__(self, params: ModelParams):
        self.p = params

    def simulate(
        self,
        X0: float,
        T: float,
        n_steps: int = 252,
        n_paths: int = 50_000,
        seed: int = 42,
        initial_regime: int = 0,
    ):
        hp = self.p.heston
        rp = self.p.regime
        X, V, S = _simulate_paths_nb(
            X0=float(X0),
            V0=float(hp.v0),
            s0=int(initial_regime),
            mu=rp.mu,
            lam_mat=rp.lambda_,
            kappa=float(hp.kappa),
            theta=float(hp.theta),
            sigma_v=float(hp.sigma_v),
            rho=float(hp.rho),
            r=float(self.p.r),
            delta=float(self.p.delta),
            T=float(T),
            n_steps=int(n_steps),
            n_paths=int(n_paths),
            seed=int(seed),
        )
        dt = T / n_steps
        times = np.linspace(0, T, n_steps + 1)
        return SimulationResult(X=X, V=V, S=S, times=times, params=self.p)


@dataclass
class SimulationResult:
    X: np.ndarray       # (n_paths, n_steps+1)
    V: np.ndarray       # (n_paths, n_steps+1)
    S: np.ndarray       # (n_paths, n_steps+1) int
    times: np.ndarray   # (n_steps+1,)
    params: ModelParams

    @property
    def n_paths(self): return self.X.shape[0]

    @property
    def n_steps(self): return self.X.shape[1] - 1

    def terminal_values(self) -> np.ndarray:
        return self.X[:, -1]

    def regime_fractions(self) -> np.ndarray:
        """Time-averaged fraction spent in each regime across all paths."""
        n_r = self.params.regime.n_regimes
        frac = np.zeros(n_r)
        total = self.S.size
        for r in range(n_r):
            frac[r] = np.sum(self.S == r) / total
        return frac

    def realized_vol(self) -> np.ndarray:
        """Annualised realised vol per path."""
        log_ret = np.diff(np.log(self.X), axis=1)
        dt = self.times[1] - self.times[0]
        return log_ret.std(axis=1) / dt ** 0.5
