"""
src/temporal_engine.py — The Paper Claim
Temporal fraud pattern detection.

This file was missing from the original codebase and caused an ImportError.
Now fully implemented with:
  - Report-before-incident date logic check
  - Day-of-week clustering (Chi-square uniformity test)
  - After-hours incident reporting
  - Month-end incident clustering
  - Input validation
  - All thresholds sourced from cfg
"""

import logging

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

REQUIRED_COLS = ["claim_id", "incident_date", "report_date"]

DEFAULT_CONFIG = {
    "chi_square_p_threshold":    0.05,   # p < 0.05 = non-random DoW distribution
    "after_hours_report_start":  22,     # 22:00
    "after_hours_report_end":    5,      # 05:00
    "month_end_day_threshold":   28,     # Day ≥ 28 = month-end cluster flag
}

FLAG_WEIGHTS = {
    "flag_report_before_incident": 40,
    "flag_dow_clustering":         25,
    "flag_after_hours_report":     20,
    "flag_month_end_cluster":      15,
}


def run(claims_df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """
    Detect temporal fraud signatures in claim data.

    Parameters
    ----------
    claims_df : from ingest.load_claims()
    config    : optional threshold overrides

    Returns
    -------
    DataFrame with one row per claim_id and temporal_risk_score.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    _validate(claims_df, REQUIRED_COLS, "claims_df")

    df = claims_df.copy()

    print("  [Temporal] Report-before-incident check...")
    df["flag_report_before_incident"] = (
        df["report_date"].notna() &
        df["incident_date"].notna() &
        (df["report_date"] < df["incident_date"])
    )

    print("  [Temporal] After-hours report check...")
    ah_start = cfg["after_hours_report_start"]
    ah_end   = cfg["after_hours_report_end"]
    df["report_hour"] = df["report_date"].dt.hour
    df["flag_after_hours_report"] = (
        df["report_hour"].notna() &
        (
            (df["report_hour"] >= ah_start) |
            (df["report_hour"] < ah_end)
        )
    )

    print("  [Temporal] Day-of-week clustering (Chi-square test)...")
    df["incident_dow"] = df["incident_date"].dt.dayofweek  # 0=Mon, 6=Sun
    dow_counts = df["incident_dow"].value_counts().reindex(range(7), fill_value=0)
    total      = dow_counts.sum()

    if total >= 14:  # Need enough data for Chi-square to be meaningful
        expected  = np.full(7, total / 7)
        _, p_val  = stats.chisquare(dow_counts.values, f_exp=expected)
        is_clustered = p_val < cfg["chi_square_p_threshold"]
    else:
        p_val        = 1.0
        is_clustered = False

    # Apply the dataset-level flag to every claim (all claims share the DoW distribution)
    df["flag_dow_clustering"] = is_clustered
    logger.info("DoW Chi-square p=%.4f — clustered=%s", p_val, is_clustered)

    print("  [Temporal] Month-end incident clustering...")
    df["incident_day"]          = df["incident_date"].dt.day
    df["flag_month_end_cluster"] = (
        df["incident_day"].notna() &
        (df["incident_day"] >= cfg["month_end_day_threshold"])
    )

    # Composite score
    score = pd.Series(0.0, index=df.index)
    for col, weight in FLAG_WEIGHTS.items():
        if col in df.columns:
            score += df[col].fillna(False).astype(float) * weight

    df["temporal_risk_score"] = score.round(1).clip(0, 100)

    out_cols = [
        "claim_id",
        "flag_report_before_incident",
        "flag_after_hours_report",
        "flag_dow_clustering",
        "flag_month_end_cluster",
        "incident_dow",
        "report_hour",
        "temporal_risk_score",
    ]
    return (
        df[[c for c in out_cols if c in df.columns]]
        .sort_values("temporal_risk_score", ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate(df: pd.DataFrame, required: list, name: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
