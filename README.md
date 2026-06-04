# Real Options Engine
### Regime-Switching Stochastic Volatility · LSM Monte Carlo · Crank-Nicolson PDE

> A production-grade quantitative engine for pricing corporate real options under genuine macroeconomic uncertainty — capturing business cycles, recession-driven volatility spikes, and credit-constrained investment timing.

---

## The Problem This Solves

Standard real options models (Black-Scholes framework, constant volatility) systematically **misprice strategic investments** because they ignore two empirically documented phenomena:

1. **Regime switching** — firms operate in distinct macro states (expansion, recession). Cash-flow dynamics, drift, and uncertainty differ structurally across regimes. A firm timing a capacity expansion in late 2007 faces fundamentally different dynamics than the same firm in 2010.

2. **Stochastic volatility** — uncertainty is not constant. Volatility clusters, mean-reverts, and spikes during contractions. The Heston (1993) model captures this. Combined with hidden Markov regime dynamics, the resulting process matches observed equity and cash-flow distributions far better than any constant-vol alternative.

This engine solves both simultaneously.

---

## Architecture

```
real-options-engine/
├── core/
│   └── processes.py          # Two-factor SDE: Regime-Switching Heston
│                             #   dX = μ(sₜ)X dt + √V·X dW₁
│                             #   dV = κ(θ−V) dt + σᵥ√V dW₂, Corr = ρ
│                             #   sₜ ∈ {expansion, contraction}  (HMM)
├── models/
│   └── real_options.py       # Three option types (all American-style)
│                             #   ├─ RDOption        – staged R&D (compound)
│                             #   ├─ CapacityOption  – expansion/mothballing
│                             #   └─ EntryExitOption – hysteresis band
├── solvers/
│   └── pde_solver.py         # Crank-Nicolson FD for coupled PDE system
│                             #   Operator splitting: CN + regime coupling
│                             #   Greeks: Δ, Γ, Speed via FD on solution
├── calibration/
│   └── calibrate.py          # Moment-matching calibration to time series
│                             #   Differential evolution (global optimiser)
│                             #   Viterbi decoder for regime classification
├── dashboard/
│   └── app.py                # Dash/Plotly interactive dashboard
├── engine.py                 # Unified API: RealOptionsEngine
├── tests/
│   └── test_engine.py        # pytest suite (processes, pricing, PDE, sens.)
└── requirements.txt
```

---

## The Model

### Cash-Flow Dynamics

The underlying project value $X_t$ follows:

$$dX_t = \mu(s_t)\, X_t\, dt + \sqrt{V_t}\, X_t\, dW_1$$

$$dV_t = \kappa(\theta - V_t)\, dt + \sigma_v \sqrt{V_t}\, dW_2$$

$$\text{Corr}(dW_1, dW_2) = \rho$$

where $s_t \in \{0, 1\}$ is a hidden Markov chain with transition intensity matrix $\Lambda$:

$$\Lambda = \begin{pmatrix} -\lambda_{12} & \lambda_{12} \\ \lambda_{21} & -\lambda_{21} \end{pmatrix}$$

**Regime 0 (expansion):** $\mu_0 > 0$ — positive drift, lower volatility spike probability  
**Regime 1 (contraction):** $\mu_1 < 0$ — negative drift, elevated volatility

### Feller Condition

The process $V_t$ stays strictly positive when $2\kappa\theta > \sigma_v^2$ (Feller condition). The engine checks this and warns when violated.

### The PDE System

For each regime $i$, the option value $U_i(X, V, t)$ satisfies:

$$\frac{\partial U_i}{\partial t} + \frac{1}{2}V X^2 \frac{\partial^2 U_i}{\partial X^2} + \rho\sigma_v V X \frac{\partial^2 U_i}{\partial X \partial V} + \frac{1}{2}\sigma_v^2 V \frac{\partial^2 U_i}{\partial V^2} + (r-\delta)X\frac{\partial U_i}{\partial X} + \kappa(\theta - V)\frac{\partial U_i}{\partial V} - rU_i + \sum_{j \neq i} \lambda_{ij}(U_j - U_i) = 0$$

The cross-regime coupling term $\sum_{j \neq i} \lambda_{ij}(U_j - U_i)$ is handled by **operator splitting** between CN steps.

---

## Option Types

### 1. Staged R&D Investment (Compound American Option)

Models a two-phase R&D program (e.g. drug development, mining exploration):

- **Phase 1** (cost $I_1$, deadline $T_1$): decides whether to proceed to Phase 2
- **Phase 2** (cost $I_2$, deadline $T_2$): commercial launch decision
- Technical success probability $p$ modulates the phase-1 payoff
- Terminal value: $\max(m \cdot X_{T_2} - I_2,\ 0)$ where $m$ = revenue multiple

**Why regime-switching matters here:** A contraction regime mid-development dramatically changes whether continuation is NPV-positive. The model correctly captures the option to wait out the recession before committing to Phase 2.

### 2. Capacity Expansion / Mothballing (Switching Option)

Models a firm that can:
- **Expand** (pay $I_\text{expand}$, switch from low to high capacity)
- **Mothball** (recover $I_\text{contract}$, switch back to low capacity)

Captures **operational flexibility** and the hysteresis between expansion and contraction thresholds. The flexibility value $= V_\text{expand} + V_\text{contract}$ quantifies what standard NPV analysis ignores.

### 3. Market Entry / Exit (Dixit-Pindyck Hysteresis)

Models the irreversibility gap in market participation:

- Entry costs $I_\text{entry}$ (sunk)
- Exit recovers $I_\text{exit}$
- Hysteresis band: entry threshold $X^* > $ exit threshold $X^{**}$

The engine computes both thresholds and the width of the inaction band, which widens during high-volatility (contraction) regimes — consistent with the empirical finding that investment collapses more than NPV alone would predict during recessions.

---

## Solvers

### Least-Squares Monte Carlo (Longstaff-Schwartz)

The default solver. Extended for the two-factor state space $(X, V, s)$:

**Regression basis** at each exercise opportunity:
$$\Phi(X, V, s) = [1,\ \tilde{X},\ \tilde{V},\ \mathbf{1}_{s=0},\ \mathbf{1}_{s=1},\ \tilde{X}^2,\ \tilde{V}^2,\ \tilde{X}\tilde{V},\ \tilde{X}\mathbf{1}_{s=0},\ \tilde{X}\mathbf{1}_{s=1},\ \ldots]$$

Ridge regression ($\lambda = 10^{-6}$) ensures numerical stability. Regime-indicator interaction terms allow the continuation-value estimate to reflect the different investment thresholds across macro states.

### Crank-Nicolson Finite Difference

For the 1D PDE (variance collapsed to $\theta$, tractable for rapid comparative statics):

- Implicit/explicit splitting: $A_\text{impl}\ U^{n+1} = A_\text{expl}\ U^n + \text{coupling}$
- Tridiagonal systems solved via `scipy.linalg.solve_banded`
- Operator splitting for regime coupling: first-order matrix exponential
- American constraint applied at each time step

Greeks ($\Delta$, $\Gamma$, Speed) computed by finite difference on the PDE solution grid.

---

## Performance

The simulation kernel is Numba JIT-compiled with `@njit(parallel=True)`:

| Config | Paths | Steps | Time |
|--------|-------|-------|------|
| Default MC | 50,000 | 252 | ~3–6 s |
| Fast MC | 20,000 | 100 | ~0.5–1 s |
| PDE (1D) | — | 200 | ~0.2 s |

First call includes JIT compilation overhead (~10–20 s); subsequent calls are at C speed.

---

## Calibration

The `ModelCalibrator` fits all 9 parameters to a historical return series via moment matching:

| Moment | Weight | Why |
|--------|--------|-----|
| Mean log-return | 1× | Drift identification |
| Standard deviation | 3× | Vol level |
| Skewness | 2× | Asymmetry / regime asymmetry |
| Excess kurtosis | 1× | Fat tails / vol-of-vol |
| Vol clustering | 2× | GARCH-like persistence |

Global optimisation via `scipy.optimize.differential_evolution`. Viterbi decoding then classifies the historical series into expansion/contraction states.

---

## Usage

```python
from engine import RealOptionsEngine
import numpy as np

# Default parameters (two-state expansion/contraction, Heston SV)
engine = RealOptionsEngine(n_paths=50_000, n_steps=252)

# Price a staged R&D option
result = engine.price_rd_option(
    X0=100,              # Current project NPV indicator
    I1=20, I2=80,        # Phase 1 and 2 investment costs
    T1=2, T2=5,          # Deadlines (years)
    success_prob=0.6,    # Technical success probability
    revenue_multiple=8,  # NPV = 8 × X at launch
)
print(result.summary())
# option_value    47.23
# intrinsic_value 28.00
# time_value      19.23
# ...

# Sensitivity analysis
df = engine.sensitivity_analysis(
    "rd",
    base_kwargs={"X0":100, "I1":20, "I2":80, "T1":2, "T2":5,
                 "success_prob":0.6, "revenue_multiple":8},
    param="X0",
    values=np.linspace(50, 200, 20),
)

# Calibrate to historical data
returns = np.diff(np.log(your_cashflow_series))
engine = RealOptionsEngine.from_calibration(returns)

# PDE pricing
def payoff(X): return np.maximum(8 * X - 80, 0)
pde_result = engine.price_pde(payoff, T=5)

# Launch interactive dashboard
# cd real-options-engine && python dashboard/app.py
```

---

## Dashboard

```bash
pip install -r requirements.txt
python dashboard/app.py
# → http://localhost:8050
```

Four panels:
1. **Option Pricer** — configure all model and option parameters, view value breakdown and exercise boundary
2. **Simulation Viewer** — fan chart of cash-flow paths with regime coloring, stochastic vol paths, regime prevalence over time
3. **Sensitivity Analysis** — one-dimensional sweeps across any parameter
4. **PDE Solver** — option value surface and Delta by regime

---

## Tests

```bash
pytest tests/ -v
```

The suite covers:
- Feller condition checking
- Variance non-negativity (full truncation scheme)
- Regime transition probabilities
- Option value monotonicity in X0 and investment costs
- American ≥ European value ordering
- Hysteresis band ordering (entry threshold > exit threshold)
- Sensitivity monotonicity

---

## Theoretical Foundations

| Component | Reference |
|-----------|-----------|
| Heston stochastic volatility | Heston (1993) *RFS* |
| Regime-switching diffusions | Hamilton (1989) *Econometrica* |
| Least-Squares Monte Carlo | Longstaff & Schwartz (2001) *RFS* |
| Real options under uncertainty | Dixit & Pindyck (1994) *Princeton UP* |
| Hysteresis and irreversibility | Dixit (1989) *AER* |
| Crank-Nicolson for Heston | Haentjens & in 't Hout (2012) |
| Full truncation scheme | Lord et al. (2010) *QF* |
| Regime-switching PDEs | Buffington & Elliott (2002) |

---

## Target Audience

This codebase is designed to demonstrate analytical capability to:

- **IMF / World Bank** — macro-financial investment analysis under uncertainty
- **Quantitative research desks** — regime-aware derivatives pricing
- **Corporate finance teams** — strategic investment decision support
- **Systemic risk analysts** — business cycle interaction with investment irreversibility

---

*Built by Kgosi Mokoena — github.com/The-House-Of-Kgosi*
