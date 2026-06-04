"""
tests/test_engine.py
────────────────────
Unit tests for the Real Options Engine.
Run with: pytest tests/ -v
"""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.processes import ModelParams, RegimeParams, HestonParams, RegimeSwitchingHestonSimulator
from engine import RealOptionsEngine
from solvers.pde_solver import CrankNicolsonSolver, PDEGrid


# ─────────────────────────────────────────────────────────────────────────────
# Core process tests
# ─────────────────────────────────────────────────────────────────────────────

class TestProcesses:

    def test_default_params(self):
        p = ModelParams.default()
        assert p.regime.n_regimes == 2
        assert p.heston.kappa > 0

    def test_feller_condition(self):
        hp = HestonParams(kappa=2.0, theta=0.04, sigma_v=0.3, rho=-0.6, v0=0.04)
        assert hp.check_feller()
        hp_bad = HestonParams(kappa=0.1, theta=0.01, sigma_v=1.0)
        assert not hp_bad.check_feller()

    def test_simulation_shape(self):
        params = ModelParams.default()
        sim = RegimeSwitchingHestonSimulator(params)
        res = sim.simulate(X0=100.0, T=1.0, n_steps=50, n_paths=200, seed=1)
        assert res.X.shape == (200, 51)
        assert res.V.shape == (200, 51)
        assert res.S.shape == (200, 51)

    def test_variance_non_negative(self):
        params = ModelParams.default()
        sim = RegimeSwitchingHestonSimulator(params)
        res = sim.simulate(X0=100.0, T=2.0, n_steps=100, n_paths=500, seed=7)
        assert np.all(res.V >= 0), "Variance turned negative – full truncation failed"

    def test_regime_transitions(self):
        params = ModelParams.default()
        sim = RegimeSwitchingHestonSimulator(params)
        res = sim.simulate(X0=100.0, T=5.0, n_steps=250, n_paths=1000, seed=2)
        frac = res.regime_fractions()
        assert frac.sum() == pytest.approx(1.0, abs=0.01)
        # With default params, both regimes should be visited
        assert frac[0] > 0.1 and frac[1] > 0.1

    def test_cash_flow_positive(self):
        params = ModelParams.default()
        sim = RegimeSwitchingHestonSimulator(params)
        res = sim.simulate(X0=100.0, T=1.0, n_steps=50, n_paths=200, seed=3)
        assert np.all(res.X > 0), "Cash flow went non-positive"

    def test_initial_values(self):
        params = ModelParams.default()
        sim = RegimeSwitchingHestonSimulator(params)
        res = sim.simulate(X0=150.0, T=1.0, n_steps=50, n_paths=100, seed=4)
        assert np.all(res.X[:, 0] == pytest.approx(150.0, rel=1e-6))
        assert np.all(res.V[:, 0] == pytest.approx(params.heston.v0, rel=1e-6))


# ─────────────────────────────────────────────────────────────────────────────
# Option pricing tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRDOption:

    @pytest.fixture
    def engine(self):
        return RealOptionsEngine(n_paths=5_000, n_steps=50, seed=42)

    def test_rd_option_positive(self, engine):
        result = engine.price_rd_option(X0=100, I1=20, I2=80, T1=2, T2=5)
        assert result.values["option_value"] > 0

    def test_rd_option_monotone_in_X0(self, engine):
        v_low  = engine.price_rd_option(X0=50,  I1=20, I2=80).values["option_value"]
        v_high = engine.price_rd_option(X0=150, I1=20, I2=80).values["option_value"]
        assert v_high > v_low, "Option value should increase with X0"

    def test_rd_time_value_non_negative(self, engine):
        result = engine.price_rd_option(X0=100, I1=20, I2=80)
        assert result.values["time_value"] >= -0.5, "Time value should be approx non-negative"

    def test_rd_option_decreases_with_cost(self, engine):
        v_cheap = engine.price_rd_option(X0=100, I1=5,  I2=40).values["option_value"]
        v_exp   = engine.price_rd_option(X0=100, I1=50, I2=200).values["option_value"]
        assert v_cheap > v_exp, "Option value should fall as investment costs rise"

    def test_rd_in_the_money(self, engine):
        """Deep in-the-money R&D option should be close to intrinsic."""
        result = engine.price_rd_option(
            X0=200, I1=5, I2=20,
            success_prob=1.0, revenue_multiple=10.0
        )
        intrinsic = result.values["intrinsic_value"]
        option_v  = result.values["option_value"]
        assert option_v >= intrinsic * 0.8, "Option should be at least 80% of intrinsic when deep ITM"


class TestCapacityOption:

    @pytest.fixture
    def engine(self):
        return RealOptionsEngine(n_paths=5_000, n_steps=50, seed=42)

    def test_capacity_expand_positive(self, engine):
        result = engine.price_capacity_option(X0=100, I_expand=50, I_contract=20)
        assert result.values["expand_option_value"] >= 0

    def test_flexibility_value_positive(self, engine):
        result = engine.price_capacity_option(X0=100)
        assert result.values["total_flexibility_value"] >= 0


class TestEntryExit:

    @pytest.fixture
    def engine(self):
        return RealOptionsEngine(n_paths=5_000, n_steps=50, seed=42)

    def test_entry_option_positive(self, engine):
        result = engine.price_entry_exit_option(X0=100, I_entry=40, I_exit=15)
        assert result.values["entry_option_value"] >= 0

    def test_hysteresis_ordering(self, engine):
        """Entry threshold should be above exit threshold (hysteresis)."""
        result = engine.price_entry_exit_option(X0=100, I_entry=40, I_exit=15)
        x_star_exit  = result.values.get("exit_threshold_X_star")
        x_star_entry = result.values.get("entry_threshold_X_star")
        if x_star_exit is not None and x_star_entry is not None:
            if not (np.isnan(x_star_exit) or np.isnan(x_star_entry)):
                assert x_star_entry >= x_star_exit, \
                    f"Hysteresis violated: entry={x_star_entry:.2f} < exit={x_star_exit:.2f}"


# ─────────────────────────────────────────────────────────────────────────────
# PDE solver tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPDESolver:

    def test_pde_solves(self):
        params = ModelParams.default()
        grid = PDEGrid(N_X=80, N_V=20, N_T=50)

        def payoff(X): return np.maximum(8 * X - 80, 0)

        solver = CrankNicolsonSolver(params, grid, payoff, T=5.0, american=True)
        result = solver.solve()
        assert "U" in result
        assert result["U"].shape == (2, 81)

    def test_pde_non_negative(self):
        params = ModelParams.default()
        grid = PDEGrid(N_X=80, N_V=20, N_T=50)
        def payoff(X): return np.maximum(8 * X - 80, 0)
        solver = CrankNicolsonSolver(params, grid, payoff, T=5.0)
        result = solver.solve()
        assert np.all(result["U"] >= 0), "PDE solution went negative"

    def test_pde_american_vs_european(self):
        """American option value ≥ European."""
        params = ModelParams.default()
        grid = PDEGrid(N_X=80, N_V=20, N_T=50)
        def payoff(X): return np.maximum(8 * X - 80, 0)

        am = CrankNicolsonSolver(params, grid, payoff, T=5.0, american=True).solve()
        eu = CrankNicolsonSolver(params, grid, payoff, T=5.0, american=False).solve()

        mid = 40
        for r in range(am["U"].shape[0]):
            assert am["U"][r, mid] >= eu["U"][r, mid] - 0.1, \
                "American ≥ European violated"


# ─────────────────────────────────────────────────────────────────────────────
# Sensitivity analysis test
# ─────────────────────────────────────────────────────────────────────────────

class TestSensitivity:

    def test_sensitivity_returns_dataframe(self):
        engine = RealOptionsEngine(n_paths=2_000, n_steps=40, seed=0)
        vals = np.linspace(60, 140, 5)
        df = engine.sensitivity_analysis("rd", {"X0": 100, "I1": 20, "I2": 80,
                                                  "T1": 2, "T2": 5,
                                                  "success_prob": 0.6,
                                                  "revenue_multiple": 8.0},
                                          "X0", vals)
        assert len(df) == 5
        assert "param_value" in df.columns
        assert "option_value" in df.columns

    def test_sensitivity_monotone(self):
        engine = RealOptionsEngine(n_paths=2_000, n_steps=40, seed=0)
        vals = np.array([60, 100, 140])
        df = engine.sensitivity_analysis("rd", {"X0": 100, "I1": 20, "I2": 80,
                                                  "T1": 2, "T2": 5,
                                                  "success_prob": 0.6,
                                                  "revenue_multiple": 8.0},
                                          "X0", vals)
        ov = df["option_value"].values
        assert ov[2] > ov[0], "Option value should be monotone in X0"
