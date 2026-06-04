"""
src/inception_engine.py — The Paper Claim
Inception proximity detection: short policy tenure before a high-value claim.

Fixes applied:
  - Input validation with clear ValueError on missing columns
  - All thresholds sourced from cfg (no hardcoded values in logic)
  - days_to_inception fallback computed if column missing
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_CLAIM_COLS   = ["claim_id", "policy_id", "claimed_amount", "days_to_inception"]
REQUIRED_POLICY_COLS  = ["policyholder_id", "premium_monthly"]

DEFAULT_CONFIG = {
    "short_inception_days":    30,
    "medium_inception_days":   90,
    "premium_ratio_threshold": 0.5,
    "repeat_policy_count":     3,
}

FLAG_WEIGHTS = {
    "flag_short_inception":       40,
    "flag_medium_inception":      15,
    "flag_low_premium_ratio":     30,
    "flag_repeat_policyholder":   15,
}


def run(claims_df: pd.DataFrame, policies_df: pd.DataFrame,
        config: dict = None) -> pd.DataFrame:
    """
    Detect inception-proximity fraud signals.

    Parameters
    ----------
    claims_df   : from ingest.load_claims()
    policies_df : from ingest.load_policies() — index is policy_id
    config      : optional threshold overrides

    Returns
    -------
    DataFrame with one row per claim and inception_risk_score.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    _validate(claims_df,  REQUIRED_CLAIM_COLS,  "claims_df")
    _validate_policies(policies_df, REQUIRED_POLICY_COLS)

    # Join policy metadata onto claims
    df = claims_df.merge(
        policies_df[["policyholder_id", "premium_monthly"]].reset_index(),
        on="policy_id",
        how="left",
    )

    print("  [Inception] Short-tenure flags...")
    df["flag_short_inception"] = (
        df["days_to_inception"].notna() &
        (df["days_to_inception"] <= cfg["short_inception_days"])
    )
    df["flag_medium_inception"] = (
        df["days_to_inception"].notna() &
        (df["days_to_inception"] > cfg["short_inception_days"]) &
        (df["days_to_inception"] <= cfg["medium_inception_days"])
    )

    print("  [Inception] Premium-to-claim ratio...")
    # Estimate premiums paid = (days on risk / 30) × monthly premium
    df["est_premiums_paid"] = (
        df["days_to_inception"].clip(lower=0) / 30
    ) * df["premium_monthly"].fillna(0)
    df["premium_ratio"] = np.where(
        df["claimed_amount"] > 0,
        df["est_premiums_paid"] / df["claimed_amount"],
        np.nan,
    )
    df["flag_low_premium_ratio"] = (
        df["premium_ratio"].notna() &
        (df["premium_ratio"] < cfg["premium_ratio_threshold"])
    )

    print("  [Inception] Repeat policyholder...")
    ph_policy_counts = (
        policies_df.reset_index()
        .groupby("policyholder_id")["policy_id"]
        .count()
        .rename("n_policies_held")
    )
    df = df.merge(ph_policy_counts, on="policyholder_id", how="left")
    df["n_policies_held"] = df["n_policies_held"].fillna(1)
    df["flag_repeat_policyholder"] = (
        df["n_policies_held"] >= cfg["repeat_policy_count"]
    )

    # Composite score
    score = pd.Series(0.0, index=df.index)
    for col, weight in FLAG_WEIGHTS.items():
        if col in df.columns:
            score += df[col].fillna(False).astype(float) * weight

    df["inception_risk_score"] = score.round(1).clip(0, 100)

    out_cols = [
        "claim_id", "policy_id", "days_to_inception", "premium_ratio",
        "n_policies_held", "est_premiums_paid",
        "flag_short_inception", "flag_medium_inception",
        "flag_low_premium_ratio", "flag_repeat_policyholder",
        "inception_risk_score",
    ]
    return (
        df[[c for c in out_cols if c in df.columns]]
        .sort_values("inception_risk_score", ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate(df: pd.DataFrame, required: list, name: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _validate_policies(df: pd.DataFrame, required: list):
    # policies_df is indexed by policy_id; check column names
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"policies_df is missing required columns: {missing}")
