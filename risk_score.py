"""
src/risk_score.py — The Paper Claim
Composite per-claim fraud risk scoring.

Fixes applied:
  - policies_df parameter removed — it was accepted but never used
  - Ground truth evaluation now keyed to claim_id (matches simulate_data output)
  - All thresholds sourced from cfg
  - Input validation on module DataFrames
"""

import logging

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "weights": {
        "inception": 0.35,
        "claimant":  0.25,
        "repair":    0.25,
        "temporal":  0.15,
    },
    "thresholds": {
        "low":      25,
        "medium":   50,
        "high":     70,
        "critical": 88,
    },
    "siu_referral_threshold": 70,
}


def run(
    inception_df: pd.DataFrame,
    claimant_df:  pd.DataFrame,
    repair_df:    pd.DataFrame,
    temporal_df:  pd.DataFrame,
    claims_df:    pd.DataFrame,
    config:       dict = None,
) -> pd.DataFrame:
    """
    Merge module outputs and compute composite risk scores.

    Note: policies_df removed — it is not needed at scoring time;
    policy metadata was already used inside inception_engine.run().

    Parameters
    ----------
    inception_df : output of inception_engine.run()
    claimant_df  : output of claimant_engine.run()
    repair_df    : output of repair_engine.run()
    temporal_df  : output of temporal_engine.run()
    claims_df    : raw claims (for claim_type, claimed_amount metadata)
    config       : optional threshold overrides

    Returns
    -------
    DataFrame with one row per claim, sorted by composite_risk_score desc.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    w   = cfg["weights"]

    # Start from the claims universe so every claim gets a row
    merged = claims_df[["claim_id", "policy_id", "claim_type",
                         "claimed_amount", "status"]].copy()

    for df, col in [
        (inception_df, "inception_risk_score"),
        (claimant_df,  "claimant_risk_score"),
        (repair_df,    "repair_risk_score"),
        (temporal_df,  "temporal_risk_score"),
    ]:
        if df is not None and not df.empty and col in df.columns:
            merged = merged.merge(df[["claim_id", col]], on="claim_id", how="left")
        else:
            logger.warning("Module output for '%s' is empty or missing — defaulting to 0", col)

    # Fill any modules that produced no output
    score_cols = [
        "inception_risk_score", "claimant_risk_score",
        "repair_risk_score",    "temporal_risk_score",
    ]
    for col in score_cols:
        if col not in merged.columns:
            merged[col] = 0.0
        merged[col] = merged[col].fillna(0.0)

    merged["composite_risk_score"] = (
        merged["inception_risk_score"] * w["inception"]
        + merged["claimant_risk_score"]  * w["claimant"]
        + merged["repair_risk_score"]    * w["repair"]
        + merged["temporal_risk_score"]  * w["temporal"]
    ).round(1).clip(0, 100)

    merged["risk_tier"] = merged["composite_risk_score"].apply(
        lambda s: _classify(s, cfg["thresholds"])
    )
    merged["siu_referred"] = (
        merged["composite_risk_score"] >= cfg["siu_referral_threshold"]
    )

    merged = merged.sort_values("composite_risk_score", ascending=False).reset_index(drop=True)
    merged.insert(0, "rank", range(1, len(merged) + 1))
    return merged


def evaluate(
    risk_df:      pd.DataFrame,
    ground_truth: dict,
    threshold:    float = 40.0,
) -> dict:
    """
    Evaluate detection accuracy against ground truth.

    Parameters
    ----------
    risk_df      : output of risk_score.run()
    ground_truth : dict mapping claim_id → set of fraud_types
                   (keyed to claim_id, not policy_id)
    threshold    : composite_risk_score cutoff for "flagged"

    Returns
    -------
    Dict with precision, recall, f1, and confusion counts.
    """
    if not ground_truth:
        return {}

    all_claims  = set(risk_df["claim_id"])
    fraud_claims= set(ground_truth.keys()) & all_claims
    flagged     = set(risk_df.loc[risk_df["composite_risk_score"] >= threshold, "claim_id"])

    tp = len(flagged & fraud_claims)
    fp = len(flagged - fraud_claims)
    fn = len(fraud_claims - flagged)
    tn = len(all_claims - flagged - fraud_claims)

    p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    return {
        "precision":     round(p,  3),
        "recall":        round(r,  3),
        "f1":            round(f1, 3),
        "true_positives":  tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives":  tn,
        "flagged":         len(flagged),
        "fraud_claims":    len(fraud_claims),
        "threshold":       threshold,
    }


def portfolio_summary(risk_df: pd.DataFrame) -> dict:
    t = risk_df["risk_tier"].value_counts().to_dict()
    siu = int(risk_df["siu_referred"].sum()) if "siu_referred" in risk_df.columns else 0
    return {
        "total_claims":   len(risk_df),
        "critical":       t.get("critical", 0),
        "high":           t.get("high",     0),
        "medium":         t.get("medium",   0),
        "low":            t.get("low",      0),
        "siu_referred":   siu,
        "avg_score":      round(risk_df["composite_risk_score"].mean(), 1),
        "top_claim":      risk_df.iloc[0]["claim_id"] if len(risk_df) else None,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _classify(score: float, thresholds: dict) -> str:
    if score >= thresholds["critical"]: return "critical"
    if score >= thresholds["high"]:     return "high"
    if score >= thresholds["medium"]:   return "medium"
    return "low"
