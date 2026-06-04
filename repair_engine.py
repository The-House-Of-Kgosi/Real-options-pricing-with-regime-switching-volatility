"""
src/repair_engine.py — The Paper Claim
Inflated repair quotes and fictitious parts detection.

Fixes applied:
  - Round-number detection expanded: catches R9,999 / R14,990 / R24,999 patterns
    in addition to clean multiples of 500
  - Input validation added
  - All thresholds sourced from cfg
"""

import logging

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

REQUIRED_COLS = [
    "repair_id", "claim_id", "shop_id", "quoted_amount",
    "labour_hours", "labour_rate", "submission_date", "inspection_date",
]

DEFAULT_CONFIG = {
    "labour_rate_benchmark_max": 850.0,  # ZAR/hr — SA industry ceiling
    "shop_freq_z_threshold":     2.0,
}

FLAG_WEIGHTS = {
    "flag_labour_above_benchmark": 30,
    "flag_round_number_quote":     20,
    "flag_shop_concentration":     25,
    "flag_submit_before_inspect":  25,
}


def run(repairs_df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """
    Detect repair quantum fraud signals.

    Parameters
    ----------
    repairs_df : from ingest.load_repairs()
    config     : optional threshold overrides

    Returns
    -------
    DataFrame with one row per claim_id and repair_risk_score.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    _validate(repairs_df, REQUIRED_COLS, "repairs_df")
    df = repairs_df.copy()

    print("  [Repair] Labour rate benchmark check...")
    df["flag_labour_above_benchmark"] = (
        df["labour_rate"].notna() &
        (df["labour_rate"] > cfg["labour_rate_benchmark_max"])
    )

    print("  [Repair] Suspicious round-number quote detection...")
    df["flag_round_number_quote"] = df["quoted_amount"].apply(_is_suspicious_round)

    print("  [Repair] Shop frequency anomaly (Z-score)...")
    shop_counts = df.groupby("shop_id")["claim_id"].count()
    if len(shop_counts) >= 3:
        z             = stats.zscore(shop_counts, nan_policy="omit")
        outlier_shops = set(shop_counts.index[np.abs(z) > cfg["shop_freq_z_threshold"]])
    else:
        outlier_shops = set()
    df["flag_shop_concentration"] = df["shop_id"].isin(outlier_shops)

    print("  [Repair] Submission-before-inspection check...")
    df["flag_submit_before_inspect"] = (
        df["submission_date"].notna() &
        df["inspection_date"].notna() &
        (df["submission_date"] < df["inspection_date"])
    )

    # Aggregate to claim level — any flag on any repair record triggers the claim flag
    agg = df.groupby("claim_id").agg(
        flag_labour_above_benchmark=("flag_labour_above_benchmark", "any"),
        flag_round_number_quote=("flag_round_number_quote",     "any"),
        flag_shop_concentration=("flag_shop_concentration",     "any"),
        flag_submit_before_inspect=("flag_submit_before_inspect","any"),
        avg_labour_rate=("labour_rate",    "mean"),
        total_quoted=("quoted_amount",     "sum"),
        n_repairs=("repair_id",            "count"),
    ).reset_index()

    score = pd.Series(0.0, index=agg.index)
    for col, weight in FLAG_WEIGHTS.items():
        if col in agg.columns:
            score += agg[col].fillna(False).astype(float) * weight

    agg["repair_risk_score"] = score.round(1).clip(0, 100)
    return agg.sort_values("repair_risk_score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Round-number detection
# ---------------------------------------------------------------------------

def _is_suspicious_round(x) -> bool:
    """
    Flags amounts that exhibit common fraud padding patterns:
      1. Clean multiples of 500  (e.g. R25 000, R42 500)
      2. Amounts ending in 999   (e.g. R9 999, R24 999) — just below thresholds
      3. Amounts ending in 990   (e.g. R14 990, R29 990) — near-round padding
    """
    if pd.isna(x):
        return False
    # Pattern 1: clean 500 multiple
    if x % 500 == 0:
        return True
    # Patterns 2 & 3: last three digits of the integer part
    tail = int(x) % 1000
    return tail in (999, 990)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate(df: pd.DataFrame, required: list, name: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
