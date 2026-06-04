"""tests/test_inception_engine.py — The Paper Claim"""
import sys, os, pytest
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import inception_engine


def make_claims(days_to_inception, claimed=50000):
    return pd.DataFrame([{
        "claim_id":          "CLM-00000001",
        "policy_id":         "POL-0000001",
        "incident_date":     datetime(2024, 3, 15),
        "report_date":       datetime(2024, 3, 16),
        "claim_type":        "accident",
        "claimed_amount":    claimed,
        "settled_amount":    0.0,
        "status":            "open",
        "assessor_id":       "ASS-0001",
        "days_to_inception": days_to_inception,
    }])


def make_policies(premium=500.0, n_policies=1):
    rows = []
    for i in range(n_policies):
        rows.append({
            "policy_id":       f"POL-{i:07d}" if i > 0 else "POL-0000001",
            "policyholder_id": "PH-000001",
            "product_type":    "motor",
            "inception_date":  datetime(2024, 2, 1),
            "expiry_date":     datetime(2025, 2, 1),
            "premium_monthly": premium,
            "sum_insured":     200000.0,
            "risk_address":    "1 Test St, JHB",
            "broker_id":       "BRK-0001",
            "status":          "active",
        })
    return pd.DataFrame(rows).set_index("policy_id")


class TestShortInception:
    def test_within_30_days_flagged(self):
        r = inception_engine.run(make_claims(15), make_policies())
        assert r.iloc[0]["flag_short_inception"] == True

    def test_after_90_days_not_short_flagged(self):
        r = inception_engine.run(make_claims(120), make_policies())
        assert r.iloc[0]["flag_short_inception"] == False

    def test_medium_inception_band_31_to_90(self):
        r = inception_engine.run(make_claims(60), make_policies())
        assert r.iloc[0]["flag_medium_inception"]  == True
        assert r.iloc[0]["flag_short_inception"]   == False

    def test_exactly_30_days_is_short(self):
        r = inception_engine.run(make_claims(30), make_policies())
        assert r.iloc[0]["flag_short_inception"] == True

    def test_exactly_31_days_is_medium(self):
        r = inception_engine.run(make_claims(31), make_policies())
        assert r.iloc[0]["flag_short_inception"]  == False
        assert r.iloc[0]["flag_medium_inception"] == True


class TestPremiumRatio:
    def test_very_low_ratio_flagged(self):
        # 5 days × R500/month = R83 premiums vs R100 000 claim
        r = inception_engine.run(
            make_claims(5, claimed=100_000),
            make_policies(premium=500.0),
        )
        assert r.iloc[0]["flag_low_premium_ratio"] == True

    def test_adequate_ratio_not_flagged(self):
        # 365 days × R3000/month = R36 500 premiums vs R8000 claim — ratio > 4
        r = inception_engine.run(
            make_claims(365, claimed=8_000),
            make_policies(premium=3000.0),
        )
        assert r.iloc[0]["flag_low_premium_ratio"] == False

    def test_ratio_at_boundary(self):
        # Exactly at 0.5 threshold: ratio == threshold → not flagged (strict <)
        # 30 days × R1000/month = R1000 premiums vs R2000 claim → ratio 0.5
        r = inception_engine.run(
            make_claims(30, claimed=2_000),
            make_policies(premium=1000.0),
        )
        # ratio = 1000/2000 = 0.5 — equal to threshold, should NOT be flagged
        assert r.iloc[0]["flag_low_premium_ratio"] == False


class TestRepeatPolicyholder:
    def test_single_policy_not_flagged(self):
        r = inception_engine.run(
            make_claims(60), make_policies(n_policies=1),
            config={"repeat_policy_count": 3},
        )
        assert r.iloc[0]["flag_repeat_policyholder"] == False

    def test_three_policies_flagged(self):
        # n_policies=3 creates 3 policies under same policyholder_id
        r = inception_engine.run(
            make_claims(60), make_policies(n_policies=3),
            config={"repeat_policy_count": 3},
        )
        assert r.iloc[0]["flag_repeat_policyholder"] == True


class TestInputValidation:
    def test_missing_days_to_inception_raises(self):
        bad_claims = pd.DataFrame([{
            "claim_id": "CLM-00000001", "policy_id": "POL-0000001",
            "incident_date": datetime(2024,3,15), "report_date": datetime(2024,3,16),
            "claim_type": "accident", "claimed_amount": 50000.0,
            # days_to_inception missing
        }])
        with pytest.raises(ValueError, match="days_to_inception"):
            inception_engine.run(bad_claims, make_policies())

    def test_missing_premium_monthly_raises(self):
        bad_policies = pd.DataFrame([{
            "policy_id": "POL-0000001", "policyholder_id": "PH-000001",
            # premium_monthly missing
        }]).set_index("policy_id")
        with pytest.raises(ValueError, match="premium_monthly"):
            inception_engine.run(make_claims(30), bad_policies)
