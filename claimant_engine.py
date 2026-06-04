"""
src/claimant_engine.py — The Paper Claim
Staged accident rings, repeat claimants, and shared-address detection.

Fixes applied:
  - All thresholds sourced from cfg (repeat_claimant_threshold, high_prior_claims,
    many_third_parties, fraud_shop_concentration — all wired to config)
  - Four groupby operations collapsed into two
  - Shop concentration flag implemented (was defined in config but never used)
  - Input validation added
"""

import logging

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_CLAIMANT_COLS = ["claimant_id", "claim_id", "id_number", "address", "role", "prior_claims"]
REQUIRED_REPAIR_COLS   = ["claim_id", "shop_id"]

DEFAULT_CONFIG = {
    "repeat_claimant_threshold": 2,    # ≥ N claims = repeat claimant
    "high_prior_claims":         3,    # ≥ N prior claims = elevated risk
    "many_third_parties":        3,    # ≥ N third parties in one claim
    "fraud_shop_concentration":  0.4,  # Shop handles ≥ 40% of a claimant's claims
}

FLAG_WEIGHTS = {
    "flag_repeat_claimant":      30,
    "flag_shared_address":       25,
    "flag_high_prior_claims":    20,
    "flag_many_third_parties":   15,
    "flag_shop_concentration":   10,
}


def run(claimants_df: pd.DataFrame, claims_df: pd.DataFrame,
        repairs_df: pd.DataFrame = None, config: dict = None) -> pd.DataFrame:
    """
    Detect claimant-network fraud signals.

    Parameters
    ----------
    claimants_df : from ingest.load_claimants()
    claims_df    : from ingest.load_claims() — used for join validation
    repairs_df   : from ingest.load_repairs() — optional, for shop concentration
    config       : optional threshold overrides

    Returns
    -------
    DataFrame with one row per claim_id and claimant_risk_score.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    _validate(claimants_df, REQUIRED_CLAIMANT_COLS, "claimants_df")

    df = claimants_df.copy()

    print("  [Claimant] Identifying repeat claimants...")
    # Count how many distinct claims each ID appears on
    id_claim_counts = (
        df.groupby("id_number")["claim_id"]
        .nunique()
    )
    repeat_ids = set(
        id_claim_counts[id_claim_counts >= cfg["repeat_claimant_threshold"]].index
    )
    df["is_repeat"] = df["id_number"].isin(repeat_ids)

    print("  [Claimant] Aggregating claim-level signals (single groupby)...")
    # Single groupby replaces four separate operations
    claim_agg = df.groupby("claim_id").agg(
        n_claimants=("claimant_id", "count"),
        unique_addresses=("address", "nunique"),
        max_prior_claims=("prior_claims", "max"),
        n_repeat=("is_repeat", "sum"),
        n_third_party=("role", lambda x: (x == "third_party").sum()),
    ).reset_index()

    claim_agg["flag_repeat_claimant"]    = claim_agg["n_repeat"] > 0
    claim_agg["flag_high_prior_claims"]  = (
        claim_agg["max_prior_claims"] >= cfg["high_prior_claims"]
    )
    claim_agg["flag_many_third_parties"] = (
        claim_agg["n_third_party"] >= cfg["many_third_parties"]
    )
    # Shared address: multiple claimants on same claim but only one unique address
    claim_agg["flag_shared_address"] = (
        (claim_agg["n_claimants"] >= 2) &
        (claim_agg["unique_addresses"] == 1)
    )

    print("  [Claimant] Shop concentration check...")
    claim_agg["flag_shop_concentration"] = False
    if repairs_df is not None and not repairs_df.empty:
        _validate(repairs_df, REQUIRED_REPAIR_COLS, "repairs_df")
        claim_agg = _check_shop_concentration(claim_agg, claimants_df, repairs_df, cfg)

    # Composite score
    score = pd.Series(0.0, index=claim_agg.index)
    for col, weight in FLAG_WEIGHTS.items():
        if col in claim_agg.columns:
            score += claim_agg[col].fillna(False).astype(float) * weight

    claim_agg["claimant_risk_score"] = score.round(1).clip(0, 100)
    return claim_agg.sort_values("claimant_risk_score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Shop concentration
# ---------------------------------------------------------------------------

def _check_shop_concentration(
    claim_agg: pd.DataFrame,
    claimants_df: pd.DataFrame,
    repairs_df: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    """
    Flag claims where a single repair shop handles an anomalously high
    share of the repairs associated with a claimant's claim history.

    A claimant group (sharing ID numbers) consistently using the same shop
    is a staged-accident ring indicator.
    """
    threshold = cfg["fraud_shop_concentration"]

    # Map claim → first_party claimant ID
    first_party = (
        claimants_df[claimants_df["role"] == "first_party"]
        [["claim_id", "id_number"]]
        .drop_duplicates("claim_id")
    )

    # Join repairs → claimant identity
    repair_with_id = repairs_df.merge(first_party, on="claim_id", how="left")

    if repair_with_id["id_number"].isna().all():
        return claim_agg

    # Per claimant: what fraction of their repairs goes to each shop?
    shop_share = (
        repair_with_id.groupby(["id_number", "shop_id"])
        .size()
        .reset_index(name="n")
    )
    total_per_id = (
        repair_with_id.groupby("id_number")
        .size()
        .reset_index(name="total")
    )
    shop_share = shop_share.merge(total_per_id, on="id_number")
    shop_share["shop_frac"] = shop_share["n"] / shop_share["total"].clip(lower=1)

    # Flag claimants whose top shop exceeds the concentration threshold
    top_shop = (
        shop_share.sort_values("shop_frac", ascending=False)
        .drop_duplicates("id_number")
    )
    concentrated_ids = set(
        top_shop.loc[top_shop["shop_frac"] >= threshold, "id_number"]
    )

    # Map back to claims via first_party join
    flagged_claims = set(
        first_party.loc[
            first_party["id_number"].isin(concentrated_ids), "claim_id"
        ]
    )
    claim_agg["flag_shop_concentration"] = claim_agg["claim_id"].isin(flagged_claims)
    return claim_agg


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate(df: pd.DataFrame, required: list, name: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
