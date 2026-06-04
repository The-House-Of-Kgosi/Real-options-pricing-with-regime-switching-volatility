"""
calibration/calibrate.py
────────────────────────
Calibrate the regime-switching Heston model to:
  1. Observed cash-flow or equity return time series  (historical)
  2. Implied-vol surface  (risk-neutral, optional)

Uses scipy.optimize for the outer loop and the EM algorithm for
Markov-chain transition rates.

Calibration targets:
  - First four moments of log-returns conditional on regime
  - Autocorrelation structure (captures mean-reversion / vol clustering)
  - Cross-regime switching frequency (from HMM EM)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution
from scipy.stats import skew, kurtosis, norm
from typing import Tuple, Optional
from dataclasses import dataclass, asdict


@dataclass
class CalibrationResult:
    params: object           # ModelParams
    objective: float
    n_iter: int
    converged: bool
    moment_errors: dict


# ─────────────────────────────────────────────────────────────────────────────
# Moment matching objective
# ─────────────────────────────────────────────────────────────────────────────

def _model_moments(params, T: float = 1.0, n_paths: int = 5000,
                   n_steps: int = 252, seed: int = 99) -> dict:
    """Simulate and compute moments of annualised log-returns."""
    from core.processes import RegimeSwitchingHestonSimulator
    sim = RegimeSwitchingHestonSimulator(params)
    res = sim.simulate(X0=100.0, T=T, n_steps=n_steps,
                       n_paths=n_paths, seed=seed)
    log_ret = np.log(res.X[:, -1] / res.X[:, 0])
    return {
        "mean": float(np.mean(log_ret)),
        "std": float(np.std(log_ret)),
        "skew": float(skew(log_ret)),
        "kurt": float(kurtosis(log_ret)),
        "vol_cluster": float(np.corrcoef(
            np.abs(log_ret[:-1]), np.abs(log_ret[1:])
        )[0, 1]) if len(log_ret) > 1 else 0.0,
    }


def _empirical_moments(returns: np.ndarray) -> dict:
    """Compute empirical moments from a return series."""
    return {
        "mean": float(np.mean(returns)),
        "std": float(np.std(returns)),
        "skew": float(skew(returns)),
        "kurt": float(kurtosis(returns)),
        "vol_cluster": float(np.corrcoef(
            np.abs(returns[:-1]), np.abs(returns[1:])
        )[0, 1]) if len(returns) > 1 else 0.0,
    }


def moment_matching_objective(theta_vec: np.ndarray,
                               empirical: dict,
                               base_params) -> float:
    """
    Unpack parameter vector, simulate, compute squared moment errors.

    theta_vec = [mu_exp, mu_con, lambda12, lambda21,
                 kappa, theta_v, sigma_v, rho, v0]
    """
    from core.processes import RegimeParams, HestonParams, ModelParams
    try:
        mu_exp, mu_con = theta_vec[0], theta_vec[1]
        l12, l21 = max(theta_vec[2], 1e-4), max(theta_vec[3], 1e-4)
        kap = max(theta_vec[4], 0.1)
        th_v = max(theta_vec[5], 0.001)
        sv = max(theta_vec[6], 0.05)
        rho = np.clip(theta_vec[7], -0.99, 0.99)
        v0 = max(theta_vec[8], 0.001)

        regime = RegimeParams.two_state(mu_exp, mu_con, l12, l21)
        heston = HestonParams(kap, th_v, sv, rho, v0)
        params = ModelParams(regime=regime, heston=heston,
                             r=base_params.r, delta=base_params.delta)

        model = _model_moments(params, n_paths=3000, n_steps=100)

        weights = {"mean": 1.0, "std": 3.0, "skew": 2.0,
                   "kurt": 1.0, "vol_cluster": 2.0}
        loss = sum(
            w * (model[k] - empirical[k]) ** 2
            for k, w in weights.items()
            if k in model and k in empirical
        )
        return float(loss)

    except Exception:
        return 1e6


# ─────────────────────────────────────────────────────────────────────────────
# Viterbi decoding to classify regimes in historical data
# ─────────────────────────────────────────────────────────────────────────────

def viterbi_regimes(returns: np.ndarray,
                    mu: np.ndarray, sigma: np.ndarray,
                    trans_mat: np.ndarray) -> np.ndarray:
    """
    Viterbi algorithm: decode most likely regime sequence.

    Parameters
    ----------
    returns   : (T,) observed return series
    mu        : (K,) regime means
    sigma     : (K,) regime standard deviations
    trans_mat : (K, K) transition probability matrix (rows sum to 1)

    Returns
    -------
    states : (T,) most likely regime at each time
    """
    T = len(returns)
    K = len(mu)
    log_trans = np.log(trans_mat + 1e-10)

    # Emission log-probs
    log_emit = np.zeros((T, K))
    for k in range(K):
        log_emit[:, k] = norm.logpdf(returns, loc=mu[k], scale=sigma[k])

    # Initialise
    delta = np.full((T, K), -np.inf)
    psi = np.zeros((T, K), dtype=int)
    delta[0] = log_emit[0] + np.log(1.0 / K)

    for t in range(1, T):
        for k in range(K):
            trans_vals = delta[t - 1] + log_trans[:, k]
            psi[t, k] = np.argmax(trans_vals)
            delta[t, k] = trans_vals[psi[t, k]] + log_emit[t, k]

    # Backtrack
    states = np.zeros(T, dtype=int)
    states[-1] = np.argmax(delta[-1])
    for t in range(T - 2, -1, -1):
        states[t] = psi[t + 1, states[t + 1]]

    return states


# ─────────────────────────────────────────────────────────────────────────────
# Main calibration interface
# ─────────────────────────────────────────────────────────────────────────────

class ModelCalibrator:
    """
    Calibrate regime-switching Heston to historical cash-flow or return data.

    Usage
    -----
    >>> cal = ModelCalibrator(returns=my_return_series, r=0.05, delta=0.02)
    >>> result = cal.fit(method='differential_evolution')
    >>> result.params  # calibrated ModelParams
    """

    def __init__(self, returns: np.ndarray, r: float = 0.05, delta: float = 0.02):
        self.returns = returns
        self.empirical = _empirical_moments(returns)
        from core.processes import ModelParams
        self.base_params = ModelParams.default()
        self.base_params.r = r
        self.base_params.delta = delta

    def fit(self, method: str = "differential_evolution",
            maxiter: int = 200, seed: int = 0) -> CalibrationResult:
        """
        Fit model parameters.

        method : 'differential_evolution' (global) or 'nelder-mead' (local)
        """
        # Bounds: [mu_exp, mu_con, l12, l21, kappa, theta_v, sigma_v, rho, v0]
        bounds = [
            (0.0,  0.2),    # mu_exp
            (-0.15, 0.05),  # mu_con
            (0.05, 3.0),    # lambda_12
            (0.5,  5.0),    # lambda_21
            (0.5,  5.0),    # kappa
            (0.01, 0.2),    # theta_v
            (0.1,  1.0),    # sigma_v
            (-0.9, 0.0),    # rho
            (0.01, 0.2),    # v0
        ]

        x0 = np.array([0.08, -0.04, 0.3, 1.2, 2.0, 0.04, 0.3, -0.6, 0.04])

        if method == "differential_evolution":
            res = differential_evolution(
                moment_matching_objective,
                bounds=bounds,
                args=(self.empirical, self.base_params),
                seed=seed,
                maxiter=maxiter,
                tol=1e-6,
                workers=1,
                polish=True,
            )
            xopt, fopt, n_iter = res.x, res.fun, res.nit
            converged = res.success
        else:
            res = minimize(
                moment_matching_objective,
                x0,
                args=(self.empirical, self.base_params),
                method="Nelder-Mead",
                options={"maxiter": maxiter * 100, "xatol": 1e-5, "fatol": 1e-6},
                bounds=bounds,
            )
            xopt, fopt, n_iter = res.x, res.fun, res.nit
            converged = res.success

        # Reconstruct calibrated params
        from core.processes import RegimeParams, HestonParams, ModelParams
        regime = RegimeParams.two_state(xopt[0], xopt[1], xopt[2], xopt[3])
        heston = HestonParams(xopt[4], xopt[5], xopt[6], xopt[7], xopt[8])
        params = ModelParams(regime=regime, heston=heston,
                             r=self.base_params.r, delta=self.base_params.delta)

        # Compute final moment errors
        model_m = _model_moments(params, n_paths=5000)
        errors = {k: model_m[k] - self.empirical[k] for k in self.empirical}

        return CalibrationResult(
            params=params,
            objective=fopt,
            n_iter=n_iter,
            converged=converged,
            moment_errors=errors,
        )

    def decode_regimes(self, calibrated_params) -> np.ndarray:
        """Apply Viterbi to classify historical data into regimes."""
        rp = calibrated_params.regime
        hp = calibrated_params.heston
        mu = rp.mu
        sigma = np.sqrt(hp.theta) * np.ones(rp.n_regimes)
        # Transition prob matrix (annual rates → monthly probs, approximate)
        dt = 1/12
        trans = np.eye(rp.n_regimes)
        for i in range(rp.n_regimes):
            for j in range(rp.n_regimes):
                if i != j:
                    trans[i, j] = rp.lambda_[i, j] * dt
            trans[i, i] = 1.0 - trans[i, :].sum() + trans[i, i]
        return viterbi_regimes(self.returns, mu, sigma, trans)
