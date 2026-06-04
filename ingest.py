"""
src/ingest.py — The Paper Claim
Loads and validates all raw CSV inputs.

Fixes applied:
  - Required-column validation with clear error messages
  - Warnings when date coercion produces NaT values
  - Configurable DATA_DIR via environment variable
  - Ground truth keyed to claim_id (matches evaluation logic)
"""

import logging
import os
import sys

import pandas as pd

logger = logging.getLogger(__name__)

# Allow data directory override via environment variable
DATA_DIR = os.environ.get("PAPER_CLAIM_DATA_DIR", "data/raw")

# ---------------------------------------------------------------------------
# Required column definitions
# ---------------------------------------------------------------------------

REQUIRED_COLS = {
    "policies": [
        "policy_id", "policyholder_id", "product_type", "inception_date",
        "expiry_date", "premium_monthly", "sum_insured", "broker_id", "status",
    ],
    "claims": [
        "claim_id", "policy_id", "incident_date", "report_date",
        "claim_type", "claimed_amount", "days_to_inception",
    ],
    "claimants": [
        "claimant_id", "claim_id", "id_number", "address", "role", "prior_claims",
    ],
    "repairs": [
        "repair_id", "claim_id", "shop_id", "quoted_amount",
        "labour_hours", "labour_rate", "submission_date", "inspection_date",
    ],
}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_policies(path=None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "policies.csv")
    _check_file(path)
    df = pd.read_csv(path, dtype=str)
    _validate_columns(df, REQUIRED_COLS["policies"], path)

    df["inception_date"]  = _parse_dates(df, "inception_date", path)
    df["expiry_date"]     = _parse_dates(df, "expiry_date",    path)
    df["premium_monthly"] = pd.to_numeric(df["premium_monthly"], errors="coerce")
    df["sum_insured"]     = pd.to_numeric(df["sum_insured"],     errors="coerce")

    before = len(df)
    df = df.dropna(subset=["policy_id", "inception_date", "premium_monthly"])
    _log_drop(before, len(df), "policies")

    return df.set_index("policy_id")


def load_claims(path=None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "claims.csv")
    _check_file(path)
    df = pd.read_csv(path, dtype=str)
    _validate_columns(df, REQUIRED_COLS["claims"], path)

    df["incident_date"]    = _parse_dates(df, "incident_date", path)
    df["report_date"]      = _parse_dates(df, "report_date",   path)
    df["claimed_amount"]   = pd.to_numeric(df["claimed_amount"],    errors="coerce")
    df["settled_amount"]   = pd.to_numeric(df.get("settled_amount",  pd.Series()), errors="coerce")
    df["days_to_inception"]= pd.to_numeric(df["days_to_inception"], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["claim_id", "policy_id", "incident_date", "claimed_amount"])
    _log_drop(before, len(df), "claims")

    return df.sort_values("incident_date").reset_index(drop=True)


def load_claimants(path=None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "claimants.csv")
    _check_file(path)
    df = pd.read_csv(path, dtype=str)
    _validate_columns(df, REQUIRED_COLS["claimants"], path)

    df["prior_claims"] = pd.to_numeric(df["prior_claims"], errors="coerce").fillna(0).astype(int)

    before = len(df)
    df = df.dropna(subset=["claimant_id", "claim_id"])
    _log_drop(before, len(df), "claimants")

    return df


def load_repairs(path=None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "repairs.csv")
    _check_file(path)
    df = pd.read_csv(path, dtype=str)
    _validate_columns(df, REQUIRED_COLS["repairs"], path)

    for col in ["quoted_amount", "parts_cost", "labour_cost", "labour_hours", "labour_rate"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["submission_date"]  = _parse_dates(df, "submission_date",  path)
    df["inspection_date"]  = _parse_dates(df, "inspection_date",  path)

    before = len(df)
    df = df.dropna(subset=["repair_id", "claim_id", "quoted_amount"])
    _log_drop(before, len(df), "repairs")

    return df


def load_ground_truth(path=None) -> dict:
    """
    Returns dict mapping claim_id → set of fraud_types.
    Ground truth is keyed to claim_id so the evaluator can match
    flagged claims directly without a policy→claim join.
    """
    path = path or os.path.join(DATA_DIR, "fraud_ground_truth.csv")
    if not os.path.exists(path):
        logger.warning("Ground truth file not found: %s", path)
        return {}
    df = pd.read_csv(path)
    if "claim_id" not in df.columns:
        logger.error("fraud_ground_truth.csv must have a 'claim_id' column")
        return {}
    return {
        row["claim_id"]: set(row["fraud_types"].split("|"))
        for _, row in df.iterrows()
    }


def load_all(raw_dir=None) -> dict:
    raw_dir = raw_dir or DATA_DIR
    return {
        "policies":  load_policies( os.path.join(raw_dir, "policies.csv")),
        "claims":    load_claims(   os.path.join(raw_dir, "claims.csv")),
        "claimants": load_claimants(os.path.join(raw_dir, "claimants.csv")),
        "repairs":   load_repairs(  os.path.join(raw_dir, "repairs.csv")),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _check_file(path: str):
    if not os.path.exists(path):
        logger.error("File not found: %s  — run simulate_data.py first.", path)
        sys.exit(1)


def _validate_columns(df: pd.DataFrame, required: list, path: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {missing}\n"
            f"Found columns: {list(df.columns)}"
        )


def _parse_dates(df: pd.DataFrame, col: str, path: str) -> pd.Series:
    parsed = pd.to_datetime(df[col], errors="coerce")
    n_bad  = parsed.isna().sum() - df[col].isna().sum()
    if n_bad > 0:
        logger.warning("%s: %d values in '%s' could not be parsed as dates → NaT", path, n_bad, col)
    return parsed


def _log_drop(before: int, after: int, label: str):
    dropped = before - after
    if dropped:
        logger.warning("Dropped %d invalid rows from %s", dropped, label)
