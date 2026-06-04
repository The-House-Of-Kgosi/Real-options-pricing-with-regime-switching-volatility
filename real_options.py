"""
models/real_options.py
──────────────────────
Three canonical real option types:

  1. RDOption        – staged R&D investment (compound option, American)
  2. CapacityOption  – capacity expansion / mothballing (switching option)
  3. EntryExitOption – market entry and exit with hysteresis band

All three are priced via Least-Squares Monte Carlo (Longstaff-Schwartz)
adapted to the two-factor (X, V, s) state space.

The regression basis is enriched to include regime-indicator features and
variance-state polynomial terms so the continuation-value estimate properly
accounts for the regime / vol state at each exercise opportunity.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange
from dataclasses import dataclass
from typing import Optional, List
from scipy.special import laguerre


# ─────────────────────────────────────────────────────────────────────────────
# Regression basis functions for LSM
# ─────────────────────────────────────────────────────────────────────────────

def _lsm_basis(X: np.ndarray, V: np.ndarray, S: np.ndarray,
               X_ref: float, degree: int = 3) -> np.ndarray:
    """
    Build regression matrix for LSM continuation-value estimation.

    State vector per path: (x̃, ṽ, regime_0_indicator, regime_1_indicator,
                            x̃², ṽ², x̃·ṽ, x̃³, cross terms …)

    Parameters
    ----------
    X       : (n_paths,)  cash-flow values at current time slice
    V       : (n_paths,)  variance values
    S       : (n_paths,)  regime indicators (int)
    X_ref   : float       normalisation reference (e.g. investment cost I)
    degree  : int         polynomial degree (2 or 3 recommended)

    Returns
    -------
    basis   : (n_paths, n_features)
    """
    x = X / X_ref         # normalise
    v = V / 0.04          # normalise to long-run mean

    r0 = (S == 0).astype(float)
    r1 = (S == 1).astype(float)

    cols = [np.ones(len(X)), x, v, r0, r1, x**2, v**2, x*v, r0*x, r1*x]

    if degree >= 3:
        cols += [x**3, v**3, x**2*v, x*v**2, r0*x**2, r1*x**2]

    return np.column_stack(cols)


@njit(cache=True)
def _discount_factor(r: float, dt: float) -> float:
    return np.exp(-r * dt)


# ─────────────────────────────────────────────────────────────────────────────
# Generic LSM engine
# ─────────────────────────────────────────────────────────────────────────────

def lsm_price(
    payoffs: np.ndarray,          # (n_paths, n_steps+1) – immediate payoff at each node
    X: np.ndarray,                # (n_paths, n_steps+1) – cash-flow paths
    V: np.ndarray,                # (n_paths, n_steps+1) – variance paths
    S: np.ndarray,                # (n_paths, n_steps+1) – regime paths
    r: float,
    dt: float,
    X_ref: float,
    in_the_money_mask: Optional[np.ndarray] = None,
) -> tuple:
    """
    Backward induction LSM for American-style real options.

    Returns (option_price, exercise_boundary)
    """
    n_paths, n_nodes = payoffs.shape
    df = np.exp(-r * dt)

    # Initialise with terminal payoff
    cv = payoffs[:, -1].copy()        # continuation value = terminal payoff at maturity
    exercise_boundary = []

    for t in range(n_nodes - 2, 0, -1):
        # Discount one step
        cv = cv * df

        # Immediate exercise payoff
        h = payoffs[:, t]

        # Only consider paths where immediate exercise is positive
        itm = h > 0 if in_the_money_mask is None else (h > 0) & in_the_money_mask[:, t]

        if itm.sum() < 10:
            exercise_boundary.append((t * dt, np.nan))
            continue

        # Regression: E[cv | state_t, itm]
        basis = _lsm_basis(X[itm, t], V[itm, t], S[itm, t], X_ref)
        # Ridge regression for numerical stability
        A = basis.T @ basis + 1e-6 * np.eye(basis.shape[1])
        b = basis.T @ cv[itm]
        try:
            beta = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(basis, cv[itm], rcond=None)[0]

        cont_est = basis @ beta

        # Exercise decision
        exercise = itm.copy()
        exercise[itm] = h[itm] > cont_est

        cv[exercise] = h[exercise]

        # Track exercise boundary (median X value where exercise occurs)
        if exercise.sum() > 0:
            exercise_boundary.append((t * dt, np.median(X[exercise, t])))

    price = cv.mean() * np.exp(-r * dt)   # discount back to t=0
    return price, exercise_boundary


# ─────────────────────────────────────────────────────────────────────────────
# Option type 1 – R&D Investment Option (staged / compound)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RDOptionParams:
    """Parameters for a staged R&D real option."""
    I1: float           # Phase-1 investment cost (e.g. clinical trials)
    I2: float           # Phase-2 investment cost (e.g. scale-up / launch)
    T1: float           # Deadline for phase-1 exercise (years)
    T2: float           # Deadline for phase-2 exercise (years)
    success_prob: float = 0.6     # Technical success probability of phase 1
    revenue_multiple: float = 8.0 # NPV = revenue_multiple * X_T2 if launched


class RDOption:
    """
    Compound American real option for staged R&D.

    Value at T2 (inner option, phase-2):
        V₂(X) = max(revenue_multiple·X − I2, 0)

    Value at T1 (outer option, phase-1):
        V₁(X) = success_prob · E[V₂(X_{T2}) | X_{T1}] − I1   (if exercised)

    Both exercise opportunities are American (can invest early).
    """

    def __init__(self, params: RDOptionParams, r: float = 0.05):
        self.p = params
        self.r = r

    def price(self, sim_result) -> dict:
        from core.processes import SimulationResult
        res: SimulationResult = sim_result
        T = res.times[-1]
        dt = res.times[1] - res.times[0]
        n_steps = res.n_steps
        p = self.p

        # Map T1, T2 to step indices
        i1 = int(round(p.T1 / dt))
        i2 = int(round(p.T2 / dt))
        i1 = min(i1, n_steps)
        i2 = min(i2, n_steps)

        # Phase-2 payoff at each time step (inner option)
        payoff2 = np.maximum(
            p.revenue_multiple * res.X - p.I2, 0
        )  # (n_paths, n_steps+1)
        payoff2[:, :i1] = 0.0   # can only exercise phase-2 after phase-1

        # Phase-2 price using LSM over [T1, T2]
        ph2_payoffs = payoff2.copy()
        ph2_payoffs[:, i2 + 1:] = 0.0

        v2, eb2 = lsm_price(
            payoffs=ph2_payoffs,
            X=res.X, V=res.V, S=res.S,
            r=self.r, dt=dt, X_ref=p.I2
        )

        # Phase-1 payoff: success_prob * continuation_of_phase2 - I1
        # Here we approximate the continuation as the discounted phase-2 value
        # computed per-path at T1
        ph1_payoff = np.zeros_like(res.X)
        # At each step up to T1, payoff = max(p.success_prob * E[V2] - I1, 0)
        # Approximate E[V2] at node t via the terminal phase-2 cash flow
        inner = p.success_prob * np.maximum(
            p.revenue_multiple * res.X - p.I2, 0
        ) - p.I1
        ph1_payoff[:, :i1 + 1] = np.maximum(inner[:, :i1 + 1], 0)

        v1, eb1 = lsm_price(
            payoffs=ph1_payoff,
            X=res.X, V=res.V, S=res.S,
            r=self.r, dt=dt, X_ref=p.I1
        )

        return {
            "option_value": v1,
            "phase1_value": v1,
            "phase2_value": v2,
            "exercise_boundary_phase1": eb1,
            "exercise_boundary_phase2": eb2,
            "npv_immediate": p.success_prob * (
                p.revenue_multiple * res.X[:, 0].mean() - p.I2
            ) - p.I1,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Option type 2 – Capacity Expansion / Mothballing
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CapacityOptionParams:
    """Parameters for capacity expansion with reversibility."""
    I_expand: float     # Cost to expand capacity
    I_contract: float   # Cost to mothball / contract (salvage recovery offset)
    capacity_low: float = 1.0    # Operating cashflow multiplier in low-cap state
    capacity_high: float = 2.0   # Operating cashflow multiplier in high-cap state
    T: float = 5.0
    operating_cost: float = 0.02  # Fractional ongoing cost relative to X


class CapacityOption:
    """
    Switching option: firm can move between two capacity states.
    Captures irreversibility and hysteresis.

    State 0 (low):  cash flow = capacity_low  * X − op_cost
    State 1 (high): cash flow = capacity_high * X − op_cost − invested (amortised)

    Option to expand: pay I_expand, switch 0→1
    Option to contract: recover I_contract (negative cost), switch 1→0
    """

    def __init__(self, params: CapacityOptionParams, r: float = 0.05):
        self.p = params
        self.r = r

    def price(self, sim_result) -> dict:
        res = sim_result
        dt = res.times[1] - res.times[0]
        p = self.p
        df = np.exp(-self.r * dt)

        # Project cash flows under low and high capacity
        cf_low  = p.capacity_low  * res.X - p.operating_cost * res.X
        cf_high = p.capacity_high * res.X - p.operating_cost * res.X

        # Value of being in each state (base NPV, no switching)
        # Simple discounted sum approximation per path
        discount_vec = np.exp(-self.r * res.times)  # (n_steps+1,)

        npv_low  = (cf_low  * discount_vec).sum(axis=1).mean() * dt
        npv_high = (cf_high * discount_vec).sum(axis=1).mean() * dt

        # Option to expand (low → high): LSM
        expand_payoff = np.maximum(
            (cf_high - cf_low) * np.cumsum(
                np.exp(-self.r * res.times) * dt
            ) - p.I_expand,
            0
        )
        # Broadcast: payoff at each time = incremental CF stream − I_expand
        incr = cf_high - cf_low   # (n_paths, n_steps+1)
        # Accumulate future incremental CF from each node
        future_pv = np.zeros_like(incr)
        future_pv[:, -1] = 0.0
        for t in range(incr.shape[1] - 2, -1, -1):
            future_pv[:, t] = (incr[:, t] * dt +
                               np.exp(-self.r * dt) * future_pv[:, t + 1])

        expand_payoff = np.maximum(future_pv - p.I_expand, 0)
        v_expand, eb_expand = lsm_price(
            expand_payoff, res.X, res.V, res.S,
            r=self.r, dt=dt, X_ref=p.I_expand
        )

        # Option to contract (high → low, receive I_contract)
        contract_payoff = np.maximum(
            -future_pv + p.I_contract, 0
        )
        v_contract, eb_contract = lsm_price(
            contract_payoff, res.X, res.V, res.S,
            r=self.r, dt=dt, X_ref=max(p.I_contract, 1.0)
        )

        return {
            "expand_option_value": v_expand,
            "contract_option_value": v_contract,
            "total_flexibility_value": v_expand + v_contract,
            "npv_low_capacity": npv_low,
            "npv_high_capacity": npv_high,
            "exercise_boundary_expand": eb_expand,
            "exercise_boundary_contract": eb_contract,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Option type 3 – Market Entry / Exit with Hysteresis
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EntryExitParams:
    """Dixit-Pindyck style entry/exit with sunk costs."""
    I_entry: float       # Sunk entry cost
    I_exit: float        # Exit cost (can be negative = salvage)
    pi_flow: float = 1.0 # Profit flow multiplier (per unit of X)
    T: float = 10.0
    initial_state: str = "out"  # 'in' or 'out'


class EntryExitOption:
    """
    Hysteresis band entry/exit model.

    Firm is either 'active' (in market) or 'inactive' (out).
    Entry costs I_entry (sunk), exit recovers I_exit.
    Dixit-Pindyck hysteresis: entry threshold X* > exit threshold X**.

    We compute:
      - V_in(X):  value of being in the market
      - V_out(X): value of being outside
      - Entry trigger X*:  enter when V_in − V_out ≥ I_entry
      - Exit  trigger X**: exit when V_in − V_out ≤ −I_exit
    """

    def __init__(self, params: EntryExitParams, r: float = 0.05):
        self.p = params
        self.r = r

    def price(self, sim_result) -> dict:
        res = sim_result
        dt = res.times[1] - res.times[0]
        p = self.p
        df = np.exp(-self.r * dt)

        # Cash-flow while active
        pi = p.pi_flow * res.X   # (n_paths, n_steps+1)

        # Accumulated discounted profit from each node forward
        pv_pi = np.zeros_like(pi)
        for t in range(pi.shape[1] - 2, -1, -1):
            pv_pi[:, t] = (pi[:, t] * dt +
                           df * pv_pi[:, t + 1])

        # Value of being IN: pv of future profits
        # Value of ENTRY option: max(pv_pi - I_entry, 0) – American
        entry_payoff = np.maximum(pv_pi - p.I_entry, 0)
        v_entry, eb_entry = lsm_price(
            entry_payoff, res.X, res.V, res.S,
            r=self.r, dt=dt, X_ref=p.I_entry
        )

        # Value of EXIT option (if currently IN): max(I_exit - pv_pi, 0)
        exit_payoff = np.maximum(p.I_exit - pv_pi, 0)
        v_exit, eb_exit = lsm_price(
            exit_payoff, res.X, res.V, res.S,
            r=self.r, dt=dt, X_ref=max(p.I_exit, 1.0)
        )

        # Hysteresis band estimation
        # Entry threshold: 10th percentile of X where entry_payoff > 0
        entry_nodes = [(t, x) for t, x in eb_entry if not np.isnan(x)]
        exit_nodes  = [(t, x) for t, x in eb_exit  if not np.isnan(x)]

        entry_x_star = np.median([x for _, x in entry_nodes]) if entry_nodes else np.nan
        exit_x_star  = np.median([x for _, x in exit_nodes])  if exit_nodes  else np.nan

        return {
            "entry_option_value": v_entry,
            "exit_option_value": v_exit,
            "total_option_value": v_entry + v_exit,
            "entry_threshold_X_star": entry_x_star,
            "exit_threshold_X_star": exit_x_star,
            "hysteresis_band": (exit_x_star, entry_x_star),
            "exercise_boundary_entry": eb_entry,
            "exercise_boundary_exit": eb_exit,
        }
