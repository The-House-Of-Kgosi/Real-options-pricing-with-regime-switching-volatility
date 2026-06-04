"""
engine.py
─────────
Top-level Real Options Engine API.

Exposes a clean interface for:
  - Configuring model parameters
  - Pricing any of the three option types (MC or PDE)
  - Running sensitivity analyses
  - Generating output tables / DataFrames

Example
-------
>>> from engine import RealOptionsEngine
>>> engine = RealOptionsEngine.default()
>>> result = engine.price_rd_option(X0=100, I1=20, I2=80, T1=2, T2=5)
>>> print(result.summary())
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional, Literal
from dataclasses import dataclass

from core.processes import (
    ModelParams, RegimeParams, HestonParams,
    RegimeSwitchingHestonSimulator
)
from models.real_options import (
    RDOption, RDOptionParams,
    CapacityOption, CapacityOptionParams,
    EntryExitOption, EntryExitParams,
)
from solvers.pde_solver import CrankNicolsonSolver, PDEGrid, compute_greeks


# ─────────────────────────────────────────────────────────────────────────────
# Result container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class OptionResult:
    option_type: str
    method: str
    values: dict
    params: ModelParams
    sim_result: Optional[object] = None
    pde_result: Optional[dict] = None

    def summary(self) -> pd.DataFrame:
        rows = []
        for k, v in self.values.items():
            if isinstance(v, (int, float, np.floating, np.integer)):
                rows.append({"metric": k, "value": round(float(v), 4)})
        return pd.DataFrame(rows).set_index("metric")

    def __repr__(self):
        return f"OptionResult({self.option_type}, method={self.method})\n" + \
               self.summary().to_string()


# ─────────────────────────────────────────────────────────────────────────────
# Engine
# ─────────────────────────────────────────────────────────────────────────────

class RealOptionsEngine:
    """
    Unified interface for real option pricing under regime-switching
    stochastic volatility.

    Parameters
    ----------
    params  : ModelParams – full model calibration
    method  : 'mc' (LSM Monte Carlo) or 'pde' (Crank-Nicolson FD)
    n_paths : int – MC paths (ignored for PDE)
    n_steps : int – time steps per path
    seed    : int – random seed for reproducibility
    """

    def __init__(
        self,
        params: Optional[ModelParams] = None,
        method: Literal["mc", "pde"] = "mc",
        n_paths: int = 50_000,
        n_steps: int = 252,
        seed: int = 42,
    ):
        self.params = params or ModelParams.default()
        self.method = method
        self.n_paths = n_paths
        self.n_steps = n_steps
        self.seed = seed
        self._sim = RegimeSwitchingHestonSimulator(self.params)

    @classmethod
    def default(cls) -> "RealOptionsEngine":
        return cls()

    @classmethod
    def from_calibration(cls, returns: np.ndarray, **kwargs) -> "RealOptionsEngine":
        """Calibrate to historical data and return a ready engine."""
        from calibration.calibrate import ModelCalibrator
        cal = ModelCalibrator(returns)
        result = cal.fit()
        return cls(params=result.params, **kwargs)

    # ── Simulation helper ───────────────────────────────────────────────────

    def _run_simulation(self, X0: float, T: float, initial_regime: int = 0):
        return self._sim.simulate(
            X0=X0, T=T,
            n_steps=self.n_steps,
            n_paths=self.n_paths,
            seed=self.seed,
            initial_regime=initial_regime,
        )

    # ── R&D Option ──────────────────────────────────────────────────────────

    def price_rd_option(
        self,
        X0: float = 100.0,
        I1: float = 20.0,
        I2: float = 80.0,
        T1: float = 2.0,
        T2: float = 5.0,
        success_prob: float = 0.6,
        revenue_multiple: float = 8.0,
        initial_regime: int = 0,
    ) -> OptionResult:
        """
        Price a staged R&D real option (compound American).

        Parameters
        ----------
        X0              : current project NPV indicator
        I1, I2          : phase-1 and phase-2 investment costs
        T1, T2          : phase-1 and phase-2 deadlines (years)
        success_prob    : probability of technical success in phase 1
        revenue_multiple: NPV = revenue_multiple × X at launch
        initial_regime  : starting regime (0=expansion, 1=contraction)
        """
        opt_p = RDOptionParams(I1=I1, I2=I2, T1=T1, T2=T2,
                               success_prob=success_prob,
                               revenue_multiple=revenue_multiple)
        T = T2
        sim = self._run_simulation(X0, T, initial_regime)
        pricer = RDOption(opt_p, r=self.params.r)
        vals = pricer.price(sim)

        # Compute time-value (option premium over intrinsic)
        intrinsic = max(success_prob * (revenue_multiple * X0 - I2) - I1, 0)
        vals["intrinsic_value"] = intrinsic
        vals["time_value"] = vals["option_value"] - intrinsic
        vals["regime_in_expansion_pct"] = sim.regime_fractions()[0] * 100

        return OptionResult("R&D Option", "LSM-MC", vals, self.params, sim)

    # ── Capacity Option ─────────────────────────────────────────────────────

    def price_capacity_option(
        self,
        X0: float = 100.0,
        I_expand: float = 50.0,
        I_contract: float = 20.0,
        capacity_low: float = 1.0,
        capacity_high: float = 2.0,
        T: float = 5.0,
        operating_cost: float = 0.02,
        initial_regime: int = 0,
    ) -> OptionResult:
        """
        Price a capacity expansion / mothballing switching option.
        """
        opt_p = CapacityOptionParams(
            I_expand=I_expand, I_contract=I_contract,
            capacity_low=capacity_low, capacity_high=capacity_high,
            T=T, operating_cost=operating_cost
        )
        sim = self._run_simulation(X0, T, initial_regime)
        pricer = CapacityOption(opt_p, r=self.params.r)
        vals = pricer.price(sim)
        vals["regime_in_expansion_pct"] = sim.regime_fractions()[0] * 100
        return OptionResult("Capacity Option", "LSM-MC", vals, self.params, sim)

    # ── Entry / Exit Option ─────────────────────────────────────────────────

    def price_entry_exit_option(
        self,
        X0: float = 100.0,
        I_entry: float = 40.0,
        I_exit: float = 15.0,
        pi_flow: float = 1.0,
        T: float = 10.0,
        initial_state: str = "out",
        initial_regime: int = 0,
    ) -> OptionResult:
        """
        Price a market entry/exit option with hysteresis band.
        """
        opt_p = EntryExitParams(
            I_entry=I_entry, I_exit=I_exit,
            pi_flow=pi_flow, T=T, initial_state=initial_state
        )
        sim = self._run_simulation(X0, T, initial_regime)
        pricer = EntryExitOption(opt_p, r=self.params.r)
        vals = pricer.price(sim)
        vals["regime_in_expansion_pct"] = sim.regime_fractions()[0] * 100
        return OptionResult("Entry/Exit Option", "LSM-MC", vals, self.params, sim)

    # ── PDE Pricing (Crank-Nicolson) ─────────────────────────────────────────

    def price_pde(
        self,
        payoff_fn,
        T: float = 5.0,
        X_max: float = 400.0,
        american: bool = True,
    ) -> OptionResult:
        """
        Price a real option via the Crank-Nicolson PDE solver.

        Parameters
        ----------
        payoff_fn : callable(X_array) → array  – terminal/exercise payoff
        T         : maturity
        X_max     : upper bound for the X grid
        american  : apply early-exercise constraint
        """
        grid = PDEGrid(X_max=X_max)
        solver = CrankNicolsonSolver(
            params=self.params, grid=grid,
            payoff_fn=payoff_fn, T=T, american=american
        )
        pde_result = solver.solve()
        greeks = compute_greeks(pde_result["X"], pde_result["U"])
        pde_result.update(greeks)

        vals = {
            "option_value_expansion": pde_result["option_value_expansion"],
            "option_value_contraction": pde_result["option_value_contraction"],
        }
        if pde_result["option_value_contraction"] is not None:
            vals["regime_spread"] = (
                pde_result["option_value_expansion"] -
                pde_result["option_value_contraction"]
            )

        return OptionResult("PDE Option", "Crank-Nicolson", vals, self.params,
                            pde_result=pde_result)

    # ── Sensitivity Analysis ─────────────────────────────────────────────────

    def sensitivity_analysis(
        self,
        option_type: str,
        base_kwargs: dict,
        param: str,
        values: np.ndarray,
    ) -> pd.DataFrame:
        """
        One-dimensional sensitivity / scenario sweep.

        Parameters
        ----------
        option_type : 'rd', 'capacity', or 'entry_exit'
        base_kwargs : base parameters for the pricing call
        param       : name of the parameter to vary (must be in base_kwargs)
        values      : array of values to sweep over

        Returns pd.DataFrame with columns [param, option_value, ...]
        """
        fn_map = {
            "rd": self.price_rd_option,
            "capacity": self.price_capacity_option,
            "entry_exit": self.price_entry_exit_option,
        }
        fn = fn_map[option_type]

        rows = []
        for v in values:
            kw = {**base_kwargs, param: v}
            result = fn(**kw)
            row = {"param_value": v}
            row.update({k: val for k, val in result.values.items()
                        if isinstance(val, (int, float, np.floating, np.integer))})
            rows.append(row)

        return pd.DataFrame(rows)

    # ── Vol surface / regime landscape ───────────────────────────────────────

    def vol_surface(
        self,
        X0_range: np.ndarray,
        T_range: np.ndarray,
        I: float = 80.0,
        revenue_multiple: float = 8.0,
    ) -> pd.DataFrame:
        """
        Compute the 'implied vol' surface for an R&D option
        across (X0, T) grid — analogous to financial option vol surface.
        """
        rows = []
        for x0 in X0_range:
            for T in T_range:
                res = self.price_rd_option(
                    X0=x0, I1=I*0.25, I2=I, T1=T*0.4, T2=T,
                    revenue_multiple=revenue_multiple
                )
                rows.append({
                    "X0": x0, "T": T,
                    "option_value": res.values.get("option_value", np.nan),
                    "time_value": res.values.get("time_value", np.nan),
                })
        return pd.DataFrame(rows)
