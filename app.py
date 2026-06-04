"""
dashboard/app.py
────────────────
Interactive Dash/Plotly dashboard for the Real Options Engine.

Panels:
  1. Model Configuration  – set regime & Heston parameters
  2. Option Pricer        – price any of the 3 option types
  3. Simulation Viewer    – path fan, regime coloring, vol surface
  4. Sensitivity Analysis – 1-D sweeps with live charts
  5. PDE Solution         – value surface and Greeks grid

Run:  python dashboard/app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, Input, Output, State, callback, dash_table
import dash_bootstrap_components as dbc

from core.processes import ModelParams, RegimeParams, HestonParams, RegimeSwitchingHestonSimulator
from engine import RealOptionsEngine

# ─────────────────────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.CYBORG],
    title="Real Options Engine",
    suppress_callback_exceptions=True,
)

CARD = {"background": "#0d1117", "border": "1px solid #21262d",
        "borderRadius": "8px", "padding": "16px"}
HEAD = {"fontFamily": "'JetBrains Mono', 'Fira Code', monospace",
        "color": "#e6edf3", "letterSpacing": "0.05em"}
SUB  = {"color": "#8b949e", "fontSize": "12px", "fontFamily": "monospace"}
ACCENT = "#58a6ff"
GREEN  = "#3fb950"
ORANGE = "#d29922"
RED    = "#f85149"

# ─────────────────────────────────────────────────────────────────────────────
# Layout helpers
# ─────────────────────────────────────────────────────────────────────────────

def slider(id_, label, min_, max_, val, step, marks=None):
    return html.Div([
        html.Div([
            html.Span(label, style={**SUB, "marginRight": "8px"}),
            html.Span(id=f"{id_}-display", style={"color": ACCENT, "fontSize": "12px", "fontFamily": "monospace"}),
        ], style={"display": "flex", "justifyContent": "space-between", "marginBottom": "4px"}),
        dcc.Slider(id=id_, min=min_, max=max_, value=val, step=step,
                   marks=marks or {}, tooltip={"placement": "bottom"},
                   className="custom-slider"),
    ], style={"marginBottom": "18px"})


def section_header(text, color=ACCENT):
    return html.Div(text, style={
        **HEAD, "fontSize": "11px", "fontWeight": "700",
        "color": color, "borderBottom": f"1px solid {color}33",
        "paddingBottom": "6px", "marginBottom": "16px",
        "textTransform": "uppercase", "letterSpacing": "0.1em",
    })


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar: model parameters
# ─────────────────────────────────────────────────────────────────────────────

sidebar = html.Div([
    html.Div([
        html.Span("⬡", style={"color": ACCENT, "fontSize": "20px"}),
        html.Span(" REAL OPTIONS ENGINE", style={**HEAD, "fontSize": "13px", "fontWeight": "700"}),
    ], style={"display": "flex", "alignItems": "center", "gap": "8px", "marginBottom": "4px"}),
    html.Div("Regime-Switching Heston · LSM-MC · Crank-Nicolson PDE",
             style={**SUB, "marginBottom": "24px"}),

    section_header("Regime Parameters"),
    slider("mu-exp",   "μ expansion",   0.0,  0.20,  0.08, 0.005),
    slider("mu-con",   "μ contraction", -0.15, 0.0, -0.04, 0.005),
    slider("lam-12",   "λ₁₂ (exp→con)", 0.05, 3.0,  0.30, 0.05),
    slider("lam-21",   "λ₂₁ (con→exp)", 0.5,  5.0,  1.20, 0.1),

    section_header("Heston SV Parameters"),
    slider("kappa",    "κ mean-reversion", 0.5, 5.0, 2.0, 0.1),
    slider("theta",    "θ long-run var",  0.01, 0.20, 0.04, 0.005),
    slider("sigma-v",  "σᵥ vol-of-vol",  0.1,  1.0,  0.30, 0.05),
    slider("rho",      "ρ correlation",  -0.95, 0.0, -0.60, 0.05),
    slider("v0",       "V₀ initial var", 0.01, 0.20, 0.04, 0.005),

    section_header("Market Parameters"),
    slider("r-rate",   "r risk-free rate", 0.01, 0.15, 0.05, 0.005),
    slider("delta",    "δ convenience yield", 0.0, 0.10, 0.02, 0.005),

    html.Div(id="feller-check", style={"marginTop": "8px"}),

], style={
    **CARD,
    "width": "260px", "minWidth": "260px", "height": "100vh",
    "overflowY": "auto", "position": "fixed", "left": 0, "top": 0,
    "borderRadius": "0", "borderRight": "1px solid #21262d", "borderLeft": "none",
    "borderTop": "none", "borderBottom": "none",
    "padding": "20px 16px",
})

# ─────────────────────────────────────────────────────────────────────────────
# Main content tabs
# ─────────────────────────────────────────────────────────────────────────────

def pricer_tab():
    return html.Div([
        dbc.Row([
            dbc.Col([
                html.Div([
                    section_header("Option Type"),
                    dcc.Dropdown(
                        id="option-type",
                        options=[
                            {"label": "⚗️  R&D Investment (Compound)", "value": "rd"},
                            {"label": "🏭  Capacity Expansion/Mothballing", "value": "capacity"},
                            {"label": "🌐  Market Entry / Exit", "value": "entry_exit"},
                        ],
                        value="rd",
                        style={"background": "#161b22", "color": "#e6edf3",
                               "border": "1px solid #30363d", "marginBottom": "20px"},
                        className="dark-dropdown",
                    ),

                    html.Div(id="option-params-panel"),

                    html.Button("▶  PRICE OPTION", id="price-btn",
                                style={
                                    "background": ACCENT, "color": "#0d1117",
                                    "border": "none", "borderRadius": "6px",
                                    "padding": "12px 24px", "width": "100%",
                                    "fontFamily": "monospace", "fontWeight": "700",
                                    "fontSize": "13px", "cursor": "pointer",
                                    "marginTop": "8px",
                                }),
                ], style=CARD),
            ], width=4),

            dbc.Col([
                html.Div(id="pricing-results", style={"height": "100%"}),
            ], width=8),
        ], style={"gap": "16px"}),
    ], style={"padding": "20px"})


def simulation_tab():
    return html.Div([
        dbc.Row([
            dbc.Col([
                html.Div([
                    section_header("Simulation Settings"),
                    html.Div([
                        html.Span("X₀ (initial value)", style=SUB),
                        dcc.Input(id="sim-x0", type="number", value=100, step=5,
                                  style={"background": "#161b22", "color": "#e6edf3",
                                         "border": "1px solid #30363d", "width": "100%",
                                         "borderRadius": "4px", "padding": "6px",
                                         "fontFamily": "monospace"}),
                    ], style={"marginBottom": "12px"}),
                    html.Div([
                        html.Span("T (years)", style=SUB),
                        dcc.Input(id="sim-T", type="number", value=5, step=0.5,
                                  style={"background": "#161b22", "color": "#e6edf3",
                                         "border": "1px solid #30363d", "width": "100%",
                                         "borderRadius": "4px", "padding": "6px",
                                         "fontFamily": "monospace"}),
                    ], style={"marginBottom": "12px"}),
                    html.Div([
                        html.Span("Display paths", style=SUB),
                        dcc.Slider(id="n-display-paths", min=10, max=200, value=50, step=10,
                                   marks={10:"10", 50:"50", 100:"100", 200:"200"},
                                   tooltip={"placement": "bottom"}),
                    ], style={"marginBottom": "20px"}),
                    html.Button("▶  SIMULATE", id="sim-btn",
                                style={
                                    "background": GREEN, "color": "#0d1117",
                                    "border": "none", "borderRadius": "6px",
                                    "padding": "10px 20px", "width": "100%",
                                    "fontFamily": "monospace", "fontWeight": "700",
                                    "cursor": "pointer",
                                }),
                ], style=CARD),
            ], width=3),
            dbc.Col([
                html.Div([
                    dcc.Graph(id="sim-paths-chart",
                              style={"height": "380px"},
                              config={"displayModeBar": False}),
                ], style=CARD),
            ], width=9),
        ], style={"marginBottom": "16px"}),
        dbc.Row([
            dbc.Col([
                html.Div([dcc.Graph(id="vol-path-chart",
                                    style={"height": "260px"},
                                    config={"displayModeBar": False})],
                         style=CARD),
            ], width=6),
            dbc.Col([
                html.Div([dcc.Graph(id="regime-chart",
                                    style={"height": "260px"},
                                    config={"displayModeBar": False})],
                         style=CARD),
            ], width=6),
        ]),
    ], style={"padding": "20px"})


def sensitivity_tab():
    return html.Div([
        dbc.Row([
            dbc.Col([
                html.Div([
                    section_header("Sensitivity Settings"),
                    html.Div([
                        html.Span("Option type", style=SUB),
                        dcc.Dropdown(id="sens-option-type",
                                     options=[
                                         {"label": "R&D Option",    "value": "rd"},
                                         {"label": "Capacity Option","value": "capacity"},
                                         {"label": "Entry/Exit",    "value": "entry_exit"},
                                     ], value="rd",
                                     style={"background": "#161b22", "color": "#e6edf3",
                                            "border": "1px solid #30363d"}),
                    ], style={"marginBottom": "12px"}),
                    html.Div([
                        html.Span("Parameter to sweep", style=SUB),
                        dcc.Dropdown(id="sens-param",
                                     options=[
                                         {"label": "X₀ (project value)", "value": "X0"},
                                         {"label": "I₁ (phase-1 cost)",  "value": "I1"},
                                         {"label": "I₂ (phase-2 cost)",  "value": "I2"},
                                         {"label": "T₂ (maturity)",      "value": "T2"},
                                         {"label": "Success probability", "value": "success_prob"},
                                         {"label": "Revenue multiple",   "value": "revenue_multiple"},
                                     ], value="X0",
                                     style={"background": "#161b22", "color": "#e6edf3",
                                            "border": "1px solid #30363d"}),
                    ], style={"marginBottom": "12px"}),
                    html.Div([
                        html.Span("Range: min / max / steps", style=SUB),
                        dbc.Row([
                            dbc.Col(dcc.Input(id="sens-min", type="number", value=50,
                                              style={"background": "#161b22", "color": "#e6edf3",
                                                     "border": "1px solid #30363d", "width": "100%",
                                                     "padding": "6px", "fontFamily": "monospace"}), width=4),
                            dbc.Col(dcc.Input(id="sens-max", type="number", value=200,
                                              style={"background": "#161b22", "color": "#e6edf3",
                                                     "border": "1px solid #30363d", "width": "100%",
                                                     "padding": "6px", "fontFamily": "monospace"}), width=4),
                            dbc.Col(dcc.Input(id="sens-steps", type="number", value=12,
                                              style={"background": "#161b22", "color": "#e6edf3",
                                                     "border": "1px solid #30363d", "width": "100%",
                                                     "padding": "6px", "fontFamily": "monospace"}), width=4),
                        ]),
                    ], style={"marginBottom": "20px"}),
                    html.Button("▶  RUN SENSITIVITY", id="sens-btn",
                                style={"background": ORANGE, "color": "#0d1117",
                                       "border": "none", "borderRadius": "6px",
                                       "padding": "10px 20px", "width": "100%",
                                       "fontFamily": "monospace", "fontWeight": "700",
                                       "cursor": "pointer"}),
                ], style=CARD),
            ], width=3),
            dbc.Col([
                html.Div([dcc.Graph(id="sens-chart",
                                    style={"height": "500px"},
                                    config={"displayModeBar": False})],
                         style=CARD),
            ], width=9),
        ]),
    ], style={"padding": "20px"})


def pde_tab():
    return html.Div([
        dbc.Row([
            dbc.Col([
                html.Div([
                    section_header("PDE Settings"),
                    html.Div([
                        html.Span("Investment cost I", style=SUB),
                        dcc.Input(id="pde-I", type="number", value=80,
                                  style={"background": "#161b22", "color": "#e6edf3",
                                         "border": "1px solid #30363d", "width": "100%",
                                         "borderRadius": "4px", "padding": "6px",
                                         "fontFamily": "monospace"}),
                    ], style={"marginBottom": "12px"}),
                    html.Div([
                        html.Span("Maturity T", style=SUB),
                        dcc.Input(id="pde-T", type="number", value=5,
                                  style={"background": "#161b22", "color": "#e6edf3",
                                         "border": "1px solid #30363d", "width": "100%",
                                         "borderRadius": "4px", "padding": "6px",
                                         "fontFamily": "monospace"}),
                    ], style={"marginBottom": "12px"}),
                    html.Div([
                        html.Span("Revenue multiple", style=SUB),
                        dcc.Input(id="pde-mult", type="number", value=8,
                                  style={"background": "#161b22", "color": "#e6edf3",
                                         "border": "1px solid #30363d", "width": "100%",
                                         "borderRadius": "4px", "padding": "6px",
                                         "fontFamily": "monospace"}),
                    ], style={"marginBottom": "20px"}),
                    html.Button("▶  SOLVE PDE", id="pde-btn",
                                style={"background": "#bc8cff", "color": "#0d1117",
                                       "border": "none", "borderRadius": "6px",
                                       "padding": "10px 20px", "width": "100%",
                                       "fontFamily": "monospace", "fontWeight": "700",
                                       "cursor": "pointer"}),
                ], style=CARD),
            ], width=3),
            dbc.Col([
                html.Div([dcc.Graph(id="pde-chart",
                                    style={"height": "500px"},
                                    config={"displayModeBar": False})],
                         style=CARD),
            ], width=9),
        ]),
    ], style={"padding": "20px"})


# Main layout
app.layout = html.Div([
    sidebar,
    html.Div([
        dcc.Tabs(id="main-tabs", value="pricer", children=[
            dcc.Tab(label="Option Pricer",   value="pricer",     style={"background": "#0d1117", "color": "#8b949e", "border": "none", "fontFamily": "monospace"},   selected_style={"background": "#161b22", "color": ACCENT,    "border": f"2px solid {ACCENT}", "borderBottom": "none", "fontFamily": "monospace"}),
            dcc.Tab(label="Simulation",      value="simulation", style={"background": "#0d1117", "color": "#8b949e", "border": "none", "fontFamily": "monospace"},   selected_style={"background": "#161b22", "color": GREEN,     "border": f"2px solid {GREEN}",  "borderBottom": "none", "fontFamily": "monospace"}),
            dcc.Tab(label="Sensitivity",     value="sensitivity",style={"background": "#0d1117", "color": "#8b949e", "border": "none", "fontFamily": "monospace"},   selected_style={"background": "#161b22", "color": ORANGE,    "border": f"2px solid {ORANGE}", "borderBottom": "none", "fontFamily": "monospace"}),
            dcc.Tab(label="PDE Solver",      value="pde",        style={"background": "#0d1117", "color": "#8b949e", "border": "none", "fontFamily": "monospace"},   selected_style={"background": "#161b22", "color": "#bc8cff", "border": "2px solid #bc8cff",  "borderBottom": "none", "fontFamily": "monospace"}),
        ], style={"borderBottom": "1px solid #21262d", "backgroundColor": "#0d1117"}),
        html.Div(id="tab-content"),
    ], style={"marginLeft": "260px", "minHeight": "100vh", "background": "#0d1117"}),

    # Hidden stores
    dcc.Store(id="model-params-store"),
    dcc.Store(id="sim-store"),
], style={"background": "#0d1117", "minHeight": "100vh"})


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────────────────────────────────────

@app.callback(Output("tab-content", "children"),
              Input("main-tabs", "value"))
def render_tab(tab):
    if tab == "pricer":      return pricer_tab()
    if tab == "simulation":  return simulation_tab()
    if tab == "sensitivity": return sensitivity_tab()
    if tab == "pde":         return pde_tab()


def _make_params(mu_exp, mu_con, lam12, lam21, kappa, theta_v, sigma_v, rho, v0, r, delta):
    regime = RegimeParams.two_state(mu_exp, mu_con, lam12, lam21)
    heston = HestonParams(kappa=kappa, theta=theta_v, sigma_v=sigma_v, rho=rho, v0=v0)
    return ModelParams(regime=regime, heston=heston, r=r, delta=delta)


# Feller check
@app.callback(
    Output("feller-check", "children"),
    [Input(s, "value") for s in ["kappa", "theta", "sigma-v"]],
)
def check_feller(kappa, theta, sigma_v):
    if kappa is None or theta is None or sigma_v is None:
        return ""
    ok = 2 * kappa * theta > sigma_v ** 2
    color = GREEN if ok else RED
    symbol = "✓" if ok else "✗"
    text = "Feller satisfied" if ok else "Feller violated – V may hit 0"
    return html.Div(f"{symbol} {text}",
                    style={"color": color, "fontSize": "11px",
                           "fontFamily": "monospace", "marginTop": "8px"})


# Slider display values
for sid in ["mu-exp", "mu-con", "lam-12", "lam-21", "kappa", "theta",
            "sigma-v", "rho", "v0", "r-rate", "delta"]:
    @app.callback(Output(f"{sid}-display", "children"), Input(sid, "value"))
    def update_display(v, _id=sid):
        return f"{v:.3f}" if v is not None else ""


# Option params panel
@app.callback(Output("option-params-panel", "children"), Input("option-type", "value"))
def update_params_panel(opt_type):
    def inp(id_, label, val, step=1):
        return html.Div([
            html.Span(label, style=SUB),
            dcc.Input(id=id_, type="number", value=val, step=step,
                      style={"background": "#161b22", "color": "#e6edf3",
                             "border": "1px solid #30363d", "width": "100%",
                             "borderRadius": "4px", "padding": "6px",
                             "fontFamily": "monospace", "marginTop": "2px"}),
        ], style={"marginBottom": "10px"})

    base = [inp("p-X0", "X₀ current project value", 100, 5)]

    if opt_type == "rd":
        return base + [
            inp("p-I1",   "I₁ phase-1 cost",        20,  5),
            inp("p-I2",   "I₂ phase-2 cost",        80,  5),
            inp("p-T1",   "T₁ phase-1 deadline (yr)", 2,  0.5),
            inp("p-T2",   "T₂ phase-2 deadline (yr)", 5,  0.5),
            inp("p-succ", "Success probability",     0.6, 0.05),
            inp("p-mult", "Revenue multiple",        8,   0.5),
        ]
    elif opt_type == "capacity":
        return base + [
            inp("p-Ie",  "I_expand cost",           50, 5),
            inp("p-Ic",  "I_contract recovery",     20, 5),
            inp("p-cl",  "Capacity low multiplier",  1, 0.1),
            inp("p-ch",  "Capacity high multiplier", 2, 0.1),
            inp("p-T2",  "T maturity (yr)",          5, 0.5),
        ]
    else:
        return base + [
            inp("p-Ien", "I_entry sunk cost",       40, 5),
            inp("p-Iex", "I_exit recovery",         15, 5),
            inp("p-pi",  "Profit flow multiplier",   1, 0.1),
            inp("p-T2",  "T maturity (yr)",         10, 0.5),
        ]


# Price option
@app.callback(
    Output("pricing-results", "children"),
    Input("price-btn", "n_clicks"),
    [State("option-type", "value"),
     State("mu-exp",  "value"), State("mu-con",   "value"),
     State("lam-12",  "value"), State("lam-21",   "value"),
     State("kappa",   "value"), State("theta",    "value"),
     State("sigma-v", "value"), State("rho",      "value"),
     State("v0",      "value"), State("r-rate",   "value"),
     State("delta",   "value"),
     State("p-X0",    "value"),
     # R&D states
     State("p-I1",    "value"), State("p-I2",   "value"),
     State("p-T1",    "value"), State("p-T2",   "value"),
     State("p-succ",  "value"), State("p-mult", "value"),
     ],
    prevent_initial_call=True,
)
def price_option(n_clicks, opt_type,
                 mu_exp, mu_con, lam12, lam21,
                 kappa, theta_v, sigma_v, rho, v0, r, delta,
                 X0,
                 I1, I2, T1, T2, succ, mult):
    if n_clicks is None:
        return html.Div("Configure parameters and click PRICE OPTION →",
                        style={**SUB, "padding": "40px", "textAlign": "center"})
    try:
        params = _make_params(mu_exp or 0.08, mu_con or -0.04,
                              lam12 or 0.3, lam21 or 1.2,
                              kappa or 2.0, theta_v or 0.04,
                              sigma_v or 0.3, rho or -0.6,
                              v0 or 0.04, r or 0.05, delta or 0.02)
        engine = RealOptionsEngine(params=params, n_paths=20_000, n_steps=100)

        if opt_type == "rd":
            result = engine.price_rd_option(
                X0=X0 or 100, I1=I1 or 20, I2=I2 or 80,
                T1=T1 or 2, T2=T2 or 5,
                success_prob=succ or 0.6,
                revenue_multiple=mult or 8,
            )
        elif opt_type == "capacity":
            result = engine.price_capacity_option(X0=X0 or 100)
        else:
            result = engine.price_entry_exit_option(X0=X0 or 100)

        # Build results display
        summary_df = result.summary().reset_index()
        metric_cards = []
        key_metrics = {
            "option_value": ("Option Value", ACCENT),
            "time_value": ("Time Value", GREEN),
            "intrinsic_value": ("Intrinsic Value", ORANGE),
            "npv_immediate": ("NPV (Immediate)", RED),
            "total_option_value": ("Total Option Value", ACCENT),
            "expand_option_value": ("Expand Option", GREEN),
            "entry_option_value": ("Entry Option", GREEN),
            "exit_option_value": ("Exit Option", ORANGE),
        }
        for k, (label, color) in key_metrics.items():
            if k in result.values and isinstance(result.values[k], (int, float, np.floating)):
                v = result.values[k]
                metric_cards.append(
                    html.Div([
                        html.Div(label, style={**SUB, "marginBottom": "4px"}),
                        html.Div(f"{v:,.2f}", style={
                            "color": color, "fontSize": "28px",
                            "fontFamily": "JetBrains Mono, Fira Code, monospace",
                            "fontWeight": "700",
                        }),
                    ], style={
                        **CARD, "flex": "1", "minWidth": "140px",
                        "borderTop": f"2px solid {color}",
                    })
                )

        # Exercise boundary chart
        eb = result.values.get("exercise_boundary_phase1") or \
             result.values.get("exercise_boundary_expand") or \
             result.values.get("exercise_boundary_entry") or []
        eb_valid = [(t, x) for t, x in eb if not np.isnan(x)]

        fig = go.Figure()
        if eb_valid:
            ts, xs = zip(*eb_valid)
            fig.add_trace(go.Scatter(
                x=ts, y=xs, mode="lines+markers",
                name="Exercise Boundary",
                line=dict(color=ACCENT, width=2),
                marker=dict(size=4),
            ))
            fig.update_layout(
                title=dict(text="Early Exercise Boundary", font=dict(color="#e6edf3", size=13, family="monospace")),
                xaxis=dict(title="Time (years)", color="#8b949e", gridcolor="#21262d"),
                yaxis=dict(title="Project Value X*", color="#8b949e", gridcolor="#21262d"),
                paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                font=dict(color="#8b949e"),
                margin=dict(t=40, b=40),
            )
        else:
            fig.update_layout(
                annotations=[dict(text="Exercise boundary data not available",
                                  showarrow=False, font=dict(color="#8b949e"))],
                paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            )

        return html.Div([
            html.Div(f"✓ {result.option_type}  ·  {result.method}  ·  {len(result.sim_result.X):,} paths",
                     style={**SUB, "marginBottom": "16px"}),
            html.Div(metric_cards, style={"display": "flex", "flexWrap": "wrap", "gap": "12px", "marginBottom": "20px"}),
            html.Div([dcc.Graph(figure=fig, style={"height": "300px"}, config={"displayModeBar": False})],
                     style=CARD),
        ])

    except Exception as e:
        return html.Div([
            html.Div("⚠ Pricing Error", style={"color": RED, "fontFamily": "monospace", "fontWeight": "700"}),
            html.Pre(str(e), style={"color": "#8b949e", "fontSize": "11px", "marginTop": "8px"}),
        ], style=CARD)


# Simulation callback
@app.callback(
    [Output("sim-paths-chart", "figure"),
     Output("vol-path-chart",  "figure"),
     Output("regime-chart",    "figure")],
    Input("sim-btn", "n_clicks"),
    [State("sim-x0",          "value"),
     State("sim-T",           "value"),
     State("n-display-paths", "value"),
     State("mu-exp",  "value"), State("mu-con",   "value"),
     State("lam-12",  "value"), State("lam-21",   "value"),
     State("kappa",   "value"), State("theta",    "value"),
     State("sigma-v", "value"), State("rho",      "value"),
     State("v0",      "value"), State("r-rate",   "value"),
     State("delta",   "value")],
    prevent_initial_call=True,
)
def run_simulation(n, X0, T, n_display,
                   mu_exp, mu_con, lam12, lam21,
                   kappa, theta_v, sigma_v, rho, v0, r, delta):
    empty_fig = go.Figure(layout=go.Layout(paper_bgcolor="#0d1117", plot_bgcolor="#0d1117"))

    try:
        params = _make_params(mu_exp or 0.08, mu_con or -0.04,
                              lam12 or 0.3, lam21 or 1.2,
                              kappa or 2.0, theta_v or 0.04,
                              sigma_v or 0.3, rho or -0.6,
                              v0 or 0.04, r or 0.05, delta or 0.02)
        sim = RegimeSwitchingHestonSimulator(params)
        T = T or 5
        res = sim.simulate(X0=X0 or 100, T=T, n_steps=100, n_paths=500, seed=42)

        times = res.times
        n_d = min(n_display or 50, res.n_paths)
        idx = np.random.choice(res.n_paths, n_d, replace=False)

        # ── Paths chart ────────────────────────────────────────────────────
        fig1 = go.Figure()
        for i in idx[:30]:
            regime_color = np.where(res.S[i] == 0, ACCENT, RED)
            fig1.add_trace(go.Scatter(
                x=times, y=res.X[i],
                mode="lines",
                line=dict(width=0.8, color=f"rgba(88,166,255,0.2)"),
                showlegend=False, hoverinfo="skip",
            ))
        # median + quantile bands
        q10 = np.percentile(res.X, 10, axis=0)
        q25 = np.percentile(res.X, 25, axis=0)
        q75 = np.percentile(res.X, 75, axis=0)
        q90 = np.percentile(res.X, 90, axis=0)
        med = np.median(res.X, axis=0)

        fig1.add_trace(go.Scatter(
            x=np.concatenate([times, times[::-1]]),
            y=np.concatenate([q90, q10[::-1]]),
            fill='toself', fillcolor="rgba(88,166,255,0.07)",
            line=dict(color='rgba(0,0,0,0)'), name="10-90th pct", showlegend=True,
        ))
        fig1.add_trace(go.Scatter(
            x=np.concatenate([times, times[::-1]]),
            y=np.concatenate([q75, q25[::-1]]),
            fill='toself', fillcolor="rgba(88,166,255,0.15)",
            line=dict(color='rgba(0,0,0,0)'), name="25-75th pct", showlegend=True,
        ))
        fig1.add_trace(go.Scatter(
            x=times, y=med, mode="lines",
            line=dict(color=ACCENT, width=2.5), name="Median",
        ))
        fig1.update_layout(
            title=dict(text="Cash-Flow Process X(t) – Regime-Switching Heston",
                       font=dict(color="#e6edf3", size=13, family="monospace")),
            xaxis=dict(title="Time (years)", color="#8b949e", gridcolor="#21262d"),
            yaxis=dict(title="Project Value", color="#8b949e", gridcolor="#21262d"),
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font=dict(color="#8b949e"), legend=dict(font=dict(color="#8b949e")),
            margin=dict(t=40, b=40),
        )

        # ── Vol chart ─────────────────────────────────────────────────────
        fig2 = go.Figure()
        for i in idx[:15]:
            fig2.add_trace(go.Scatter(
                x=times, y=np.sqrt(res.V[i]) * 100,
                mode="lines", line=dict(width=0.7, color=f"rgba(63,185,80,0.25)"),
                showlegend=False,
            ))
        vol_med = np.sqrt(np.median(res.V, axis=0)) * 100
        fig2.add_trace(go.Scatter(
            x=times, y=vol_med, mode="lines",
            line=dict(color=GREEN, width=2), name="Median Vol (%)",
        ))
        fig2.add_hline(y=np.sqrt(params.heston.theta) * 100,
                       line=dict(dash="dot", color=ORANGE, width=1.5),
                       annotation_text=f"θ = {np.sqrt(params.heston.theta)*100:.1f}%",
                       annotation_font_color=ORANGE)
        fig2.update_layout(
            title=dict(text="Stochastic Volatility √V(t)",
                       font=dict(color="#e6edf3", size=13, family="monospace")),
            xaxis=dict(color="#8b949e", gridcolor="#21262d"),
            yaxis=dict(title="Annualised Vol %", color="#8b949e", gridcolor="#21262d"),
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font=dict(color="#8b949e"), margin=dict(t=40, b=40),
        )

        # ── Regime chart ──────────────────────────────────────────────────
        frac = res.regime_fractions()
        fig3 = go.Figure()
        regime_labels = ["Expansion", "Contraction"]
        regime_colors = [ACCENT, RED]
        # Stacked area of regime prevalence over time
        for r_idx in range(params.regime.n_regimes):
            frac_t = (res.S == r_idx).mean(axis=0)
            fig3.add_trace(go.Scatter(
                x=times, y=frac_t * 100,
                name=regime_labels[r_idx] if r_idx < 2 else f"Regime {r_idx}",
                mode="lines",
                line=dict(width=2, color=regime_colors[r_idx] if r_idx < 2 else "#fff"),
                fill="tozeroy" if r_idx == 0 else "tonexty",
                fillcolor=f"rgba(88,166,255,0.2)" if r_idx == 0 else f"rgba(248,81,73,0.2)",
            ))
        fig3.update_layout(
            title=dict(text="Regime Prevalence Over Time",
                       font=dict(color="#e6edf3", size=13, family="monospace")),
            xaxis=dict(title="Time (years)", color="#8b949e", gridcolor="#21262d"),
            yaxis=dict(title="% paths in regime", color="#8b949e", gridcolor="#21262d"),
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font=dict(color="#8b949e"), legend=dict(font=dict(color="#8b949e")),
            margin=dict(t=40, b=40),
        )

        return fig1, fig2, fig3

    except Exception as e:
        err_fig = go.Figure(layout=go.Layout(
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            annotations=[dict(text=f"Error: {str(e)}", showarrow=False,
                              font=dict(color=RED))]
        ))
        return err_fig, err_fig, err_fig


# Sensitivity callback
@app.callback(
    Output("sens-chart", "figure"),
    Input("sens-btn", "n_clicks"),
    [State("sens-option-type", "value"),
     State("sens-param", "value"),
     State("sens-min",   "value"),
     State("sens-max",   "value"),
     State("sens-steps", "value"),
     State("mu-exp",  "value"), State("mu-con",   "value"),
     State("lam-12",  "value"), State("lam-21",   "value"),
     State("kappa",   "value"), State("theta",    "value"),
     State("sigma-v", "value"), State("rho",      "value"),
     State("v0",      "value"), State("r-rate",   "value"),
     State("delta",   "value")],
    prevent_initial_call=True,
)
def run_sensitivity(n, opt_type, param,
                    s_min, s_max, s_steps,
                    mu_exp, mu_con, lam12, lam21,
                    kappa, theta_v, sigma_v, rho, v0, r, delta):
    try:
        params = _make_params(mu_exp or 0.08, mu_con or -0.04,
                              lam12 or 0.3, lam21 or 1.2,
                              kappa or 2.0, theta_v or 0.04,
                              sigma_v or 0.3, rho or -0.6,
                              v0 or 0.04, r or 0.05, delta or 0.02)
        engine = RealOptionsEngine(params=params, n_paths=8_000, n_steps=80)

        values = np.linspace(s_min or 50, s_max or 200, int(s_steps or 12))
        base = {"X0": 100, "I1": 20, "I2": 80, "T1": 2, "T2": 5,
                "success_prob": 0.6, "revenue_multiple": 8.0}

        sens_df = engine.sensitivity_analysis(opt_type, base, param, values)

        # Identify numeric result columns
        result_cols = [c for c in sens_df.columns if c not in ["param_value", "regime_in_expansion_pct"]
                       and sens_df[c].notna().any()]

        colors = [ACCENT, GREEN, ORANGE, RED, "#bc8cff"]
        fig = go.Figure()
        for i, col in enumerate(result_cols[:5]):
            fig.add_trace(go.Scatter(
                x=sens_df["param_value"],
                y=sens_df[col],
                mode="lines+markers",
                name=col.replace("_", " ").title(),
                line=dict(color=colors[i % len(colors)], width=2.5),
                marker=dict(size=7, symbol="circle"),
            ))

        fig.update_layout(
            title=dict(
                text=f"Sensitivity: {param.replace('_', ' ')} → Option Value  [{opt_type.upper()}]",
                font=dict(color="#e6edf3", size=13, family="monospace"),
            ),
            xaxis=dict(title=param.replace("_", " "), color="#8b949e", gridcolor="#21262d"),
            yaxis=dict(title="Value", color="#8b949e", gridcolor="#21262d"),
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font=dict(color="#8b949e"),
            legend=dict(font=dict(color="#8b949e"), bgcolor="#0d1117",
                        bordercolor="#21262d", borderwidth=1),
            margin=dict(t=50, b=50),
            hovermode="x unified",
        )
        return fig

    except Exception as e:
        return go.Figure(layout=go.Layout(
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            annotations=[dict(text=f"Error: {str(e)}", showarrow=False, font=dict(color=RED))]
        ))


# PDE callback
@app.callback(
    Output("pde-chart", "figure"),
    Input("pde-btn", "n_clicks"),
    [State("pde-I",    "value"),
     State("pde-T",    "value"),
     State("pde-mult", "value"),
     State("mu-exp",  "value"), State("mu-con",   "value"),
     State("lam-12",  "value"), State("lam-21",   "value"),
     State("kappa",   "value"), State("theta",    "value"),
     State("sigma-v", "value"), State("rho",      "value"),
     State("v0",      "value"), State("r-rate",   "value"),
     State("delta",   "value")],
    prevent_initial_call=True,
)
def run_pde(n, I_val, T, mult,
            mu_exp, mu_con, lam12, lam21,
            kappa, theta_v, sigma_v, rho, v0, r, delta):
    try:
        params = _make_params(mu_exp or 0.08, mu_con or -0.04,
                              lam12 or 0.3, lam21 or 1.2,
                              kappa or 2.0, theta_v or 0.04,
                              sigma_v or 0.3, rho or -0.6,
                              v0 or 0.04, r or 0.05, delta or 0.02)
        I = I_val or 80
        mult = mult or 8
        T = T or 5

        def payoff_fn(X):
            return np.maximum(mult * X - I, 0)

        engine = RealOptionsEngine(params=params)
        pde_res = engine.price_pde(payoff_fn, T=T)
        X = pde_res.pde_result["X"]
        U = pde_res.pde_result["U"]
        payoff_vals = payoff_fn(X)

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=["Option Value by Regime", "Delta (∂V/∂X)"],
            horizontal_spacing=0.1,
        )

        colors_r = [ACCENT, RED]
        labels_r = ["Expansion Regime", "Contraction Regime"]
        for r_idx in range(U.shape[0]):
            fig.add_trace(go.Scatter(
                x=X, y=U[r_idx],
                name=labels_r[r_idx] if r_idx < 2 else f"Regime {r_idx}",
                line=dict(color=colors_r[r_idx] if r_idx < 2 else "#fff", width=2.5),
            ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=X, y=payoff_vals, name="Intrinsic Value",
            line=dict(color=ORANGE, width=1.5, dash="dot"),
        ), row=1, col=1)

        # Delta
        delta_greeks = pde_res.pde_result.get("delta", None)
        if delta_greeks is not None:
            for r_idx in range(U.shape[0]):
                fig.add_trace(go.Scatter(
                    x=X, y=delta_greeks[r_idx],
                    name=f"Δ {labels_r[r_idx] if r_idx < 2 else r_idx}",
                    line=dict(color=colors_r[r_idx] if r_idx < 2 else "#fff",
                              width=2, dash="solid"),
                    showlegend=False,
                ), row=1, col=2)

        fig.update_layout(
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font=dict(color="#8b949e", family="monospace"),
            legend=dict(font=dict(color="#8b949e"), bgcolor="#0d1117"),
            title=dict(text="Crank-Nicolson PDE Solution  ·  Regime-Switching Heston",
                       font=dict(color="#e6edf3", family="monospace")),
            margin=dict(t=60, b=50),
        )
        for i in [1, 2]:
            fig.update_xaxes(title_text="Project Value X", color="#8b949e",
                             gridcolor="#21262d", row=1, col=i)
        fig.update_yaxes(title_text="Option Value V(X)", color="#8b949e",
                         gridcolor="#21262d", row=1, col=1)
        fig.update_yaxes(title_text="Delta", color="#8b949e",
                         gridcolor="#21262d", row=1, col=2)
        for ann in fig.layout.annotations:
            ann.font.color = "#8b949e"
            ann.font.family = "monospace"

        return fig

    except Exception as e:
        return go.Figure(layout=go.Layout(
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            annotations=[dict(text=f"Error: {str(e)}", showarrow=False, font=dict(color=RED))]
        ))


if __name__ == "__main__":
    app.run(debug=True, port=8050)
