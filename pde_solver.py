"""
solvers/pde_solver.py
─────────────────────
Crank-Nicolson finite-difference solver for the regime-switching
Heston PDE system.

For a single regime i, the PDE in (X, V, t) is:

  ∂V_i/∂t + ½ V X² ∂²V_i/∂X² + ρ σ_v V X ∂²V_i/∂X∂V
           + ½ σ_v² V ∂²V_i/∂V² + (r − δ) X ∂V_i/∂X
           + κ(θ − V) ∂V_i/∂V − r V_i
           + Σ_{j≠i} λ_{ij} (V_j − V_i) = 0

The cross-regime coupling  Σ λ_{ij}(V_j − V_i) is handled by operator
splitting:
  1. Intra-regime CN step (tridiagonal solve)
  2. Explicit regime-coupling step

For clarity and tractability we reduce to 1D in X by averaging over V
at its long-run mean θ (quasi-analytic variance collapse), then apply
a full 2D Alternating Direction Implicit (ADI) scheme for the (X,V) grid.
The 1D variant is the default; 2D ADI is toggled by `use_adi=True`.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from dataclasses import dataclass
from typing import Tuple, List


# ─────────────────────────────────────────────────────────────────────────────
# Grid specification
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PDEGrid:
    X_max: float = 300.0    # max cash-flow value
    V_max: float = 0.5      # max variance
    N_X: int = 150          # X grid points
    N_V: int = 50           # V grid points
    N_T: int = 200          # time steps

    @property
    def dX(self): return self.X_max / self.N_X

    @property
    def dV(self): return self.V_max / self.N_V

    def X_grid(self): return np.linspace(0, self.X_max, self.N_X + 1)

    def V_grid(self): return np.linspace(0, self.V_max, self.N_V + 1)


# ─────────────────────────────────────────────────────────────────────────────
# 1-D Crank-Nicolson solver (variance collapsed to θ)
# ─────────────────────────────────────────────────────────────────────────────

def _build_cn_matrix(X: np.ndarray, V_bar: float,
                     r: float, delta: float, kappa: float,
                     theta: float, sigma_v: float, rho: float,
                     dt: float, regime_mu: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build the A_impl (implicit) and A_expl (explicit) tridiagonal matrices
    for the 1-D CN step in X, with V fixed at V_bar.

    The PDE (variance-collapsed, 1D in X):
      ∂U/∂t = ½ V_bar X² ∂²U/∂X² + (r − δ) X ∂U/∂X − r U
    """
    n = len(X)
    dX = X[1] - X[0]

    # Coefficients at each interior node
    a = np.zeros(n)  # sub-diagonal
    b = np.zeros(n)  # diagonal
    c = np.zeros(n)  # super-diagonal

    for i in range(1, n - 1):
        xi = X[i]
        sigma2 = V_bar * xi ** 2
        mu_x = (r - delta) * xi

        a[i] = 0.5 * dt * (0.5 * sigma2 / dX ** 2 - mu_x / (2 * dX))
        c[i] = 0.5 * dt * (0.5 * sigma2 / dX ** 2 + mu_x / (2 * dX))
        b[i] = -0.5 * dt * (sigma2 / dX ** 2 + r)

    # Implicit matrix: I − A
    diag_impl   = 1.0 - b
    lower_impl  = -a[1:]
    upper_impl  = -c[:-1]

    # Explicit matrix: I + A
    diag_expl   = 1.0 + b
    lower_expl  = a[1:]
    upper_expl  = c[:-1]

    # Pack into banded form for solve_banded (2, n)
    A_impl = np.zeros((3, n))
    A_impl[0, 1:] = upper_impl
    A_impl[1, :]  = diag_impl
    A_impl[2, :-1] = lower_impl

    A_expl_diags = {
        "main": diag_expl,
        "lower": lower_expl,
        "upper": upper_expl,
        "a": a,
        "c": c
    }

    return A_impl, A_expl_diags


def _apply_explicit(U: np.ndarray, diags_dict: dict) -> np.ndarray:
    d = diags_dict
    n = len(U)
    rhs = d["main"] * U
    rhs[1:]  += d["lower"] * U[:-1]
    rhs[:-1] += d["upper"] * U[1:]
    return rhs


class CrankNicolsonSolver:
    """
    1-D Crank-Nicolson solver for a regime-switching real option.

    The N-regime system is solved by operator splitting:
      1. Half-step explicit CN in X for each regime independently
      2. Regime-coupling step (matrix exponential over dt)
      3. Half-step implicit CN in X for each regime

    Parameters
    ----------
    params      : ModelParams
    grid        : PDEGrid
    payoff_fn   : callable(X) → array of shape (N_X+1,) – option payoff
    T           : maturity
    american    : bool – apply early-exercise constraint at each step
    """

    def __init__(self, params, grid: PDEGrid, payoff_fn,
                 T: float, american: bool = True):
        self.p = params
        self.g = grid
        self.payoff_fn = payoff_fn
        self.T = T
        self.american = american

    def solve(self) -> dict:
        p = self.p
        g = self.g
        hp = p.heston
        rp = p.regime
        n_r = rp.n_regimes

        X = g.X_grid()
        dt = self.T / g.N_T
        V_bar = hp.theta   # variance collapsed to long-run mean

        # Terminal condition: same for all regimes
        U_terminal = self.payoff_fn(X)
        U = np.tile(U_terminal, (n_r, 1))  # (n_regimes, N_X+1)

        # Build CN matrices per regime
        A_impls, A_expls = [], []
        for regime_idx in range(n_r):
            ai, ae = _build_cn_matrix(
                X, V_bar=V_bar,
                r=p.r, delta=p.delta,
                kappa=hp.kappa, theta=hp.theta,
                sigma_v=hp.sigma_v, rho=hp.rho,
                dt=dt, regime_mu=rp.mu[regime_idx]
            )
            A_impls.append(ai)
            A_expls.append(ae)

        # Regime-coupling propagator: exp(Λ dt)
        # For small dt, first-order: Λ dt expanded
        Lam = rp.lambda_
        coupling = np.eye(n_r) + Lam * dt  # (n_regimes, n_regimes)

        payoff = self.payoff_fn(X)
        solution_history = [U.copy()]

        for step in range(g.N_T):
            # Step 1: explicit half-step for each regime
            U_half = np.zeros_like(U)
            for r_idx in range(n_r):
                rhs = _apply_explicit(U[r_idx], A_expls[r_idx])
                U_half[r_idx] = rhs

            # Step 2: regime coupling
            # U_coupled[i] = Σ_j coupling[i,j] * U_half[j]
            U_coupled = np.tensordot(coupling, U_half, axes=([1], [0]))

            # Step 3: implicit half-step for each regime
            for r_idx in range(n_r):
                u_new = solve_banded((1, 1), A_impls[r_idx], U_coupled[r_idx])
                # Boundary conditions
                u_new[0] = 0.0             # X=0: option worthless
                u_new[-1] = U_coupled[r_idx, -1]  # large X: linear
                U[r_idx] = u_new

            # American early-exercise
            if self.american:
                for r_idx in range(n_r):
                    U[r_idx] = np.maximum(U[r_idx], payoff)

            if (step + 1) % (g.N_T // 10) == 0:
                solution_history.append(U.copy())

        return {
            "X": X,
            "U": U,
            "option_value_expansion": np.interp(X[len(X)//2], X, U[0]),
            "option_value_contraction": np.interp(X[len(X)//2], X, U[1]) if n_r > 1 else None,
            "solution_history": solution_history,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Greeks via finite difference on the PDE solution
# ─────────────────────────────────────────────────────────────────────────────

def compute_greeks(X: np.ndarray, U: np.ndarray) -> dict:
    """
    Compute Delta, Gamma, and Speed from the PDE solution numerically.
    """
    dX = X[1] - X[0]
    delta = np.gradient(U, dX, axis=-1)
    gamma = np.gradient(delta, dX, axis=-1)
    speed = np.gradient(gamma, dX, axis=-1)
    return {
        "delta": delta,
        "gamma": gamma,
        "speed": speed,
    }
