"""tests/test_repair_engine.py — The Paper Claim"""
import sys, os, pytest
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import repair_engine

CFG = {"labour_rate_benchmark_max": 850.0, "shop_freq_z_threshold": 2.0}

BASE_DATE = datetime(2024, 3, 5)


def make_repair(labour_rate=600.0, quoted=25234.50, parts=10000.0,
                labour_h=15.0, shop_id="SHOP-0001",
                sub_date=None, insp_date=None):
    return pd.DataFrame([{
        "repair_id":       "REP-00000001",
        "claim_id":        "CLM-00000001",
        "shop_id":         shop_id,
        "shop_name":       "Test Panels",
        "quoted_amount":   quoted,
        "parts_cost":      parts,
        "labour_cost":     round(labour_h * labour_rate, 2),
        "labour_hours":    labour_h,
        "labour_rate":     labour_rate,
        "submission_date": sub_date or BASE_DATE + timedelta(days=7),
        "inspection_date": insp_date or BASE_DATE + timedelta(days=5),
    }])


class TestLabourRate:
    def test_above_benchmark_flagged(self):
        r = repair_engine.run(make_repair(labour_rate=1200.0), config=CFG)
        assert r.iloc[0]["flag_labour_above_benchmark"] == True

    def test_at_benchmark_not_flagged(self):
        r = repair_engine.run(make_repair(labour_rate=850.0), config=CFG)
        assert r.iloc[0]["flag_labour_above_benchmark"] == False

    def test_below_benchmark_not_flagged(self):
        r = repair_engine.run(make_repair(labour_rate=650.0), config=CFG)
        assert r.iloc[0]["flag_labour_above_benchmark"] == False


class TestRoundNumberDetection:
    """Tests both the original pattern (500 multiples) and the new 999/990 patterns."""

    def test_exact_multiple_of_500_flagged(self):
        r = repair_engine.run(make_repair(quoted=25000.0), config=CFG)
        assert r.iloc[0]["flag_round_number_quote"] == True

    def test_exact_multiple_of_1000_flagged(self):
        r = repair_engine.run(make_repair(quoted=42000.0), config=CFG)
        assert r.iloc[0]["flag_round_number_quote"] == True

    def test_999_ending_flagged(self):
        # R9 999 — common fraud pattern to stay just below R10 000 threshold
        r = repair_engine.run(make_repair(quoted=9999.0), config=CFG)
        assert r.iloc[0]["flag_round_number_quote"] == True

    def test_24999_flagged(self):
        # R24 999 — just below SARB threshold; common in SA insurance fraud
        r = repair_engine.run(make_repair(quoted=24999.0), config=CFG)
        assert r.iloc[0]["flag_round_number_quote"] == True

    def test_990_ending_flagged(self):
        r = repair_engine.run(make_repair(quoted=14990.0), config=CFG)
        assert r.iloc[0]["flag_round_number_quote"] == True

    def test_irregular_amount_not_flagged(self):
        r = repair_engine.run(make_repair(quoted=24387.50), config=CFG)
        assert r.iloc[0]["flag_round_number_quote"] == False

    def test_nan_amount_not_flagged(self):
        import numpy as np
        r = repair_engine.run(make_repair(quoted=float("nan")), config=CFG)
        assert r.iloc[0]["flag_round_number_quote"] == False


class TestSubmitBeforeInspect:
    def test_submit_before_inspect_flagged(self):
        r = repair_engine.run(make_repair(
            sub_date=BASE_DATE + timedelta(days=1),
            insp_date=BASE_DATE + timedelta(days=5),
        ), config=CFG)
        assert r.iloc[0]["flag_submit_before_inspect"] == True

    def test_submit_after_inspect_not_flagged(self):
        r = repair_engine.run(make_repair(
            sub_date=BASE_DATE + timedelta(days=8),
            insp_date=BASE_DATE + timedelta(days=5),
        ), config=CFG)
        assert r.iloc[0]["flag_submit_before_inspect"] == False

    def test_same_day_not_flagged(self):
        r = repair_engine.run(make_repair(
            sub_date=BASE_DATE + timedelta(days=5),
            insp_date=BASE_DATE + timedelta(days=5),
        ), config=CFG)
        assert r.iloc[0]["flag_submit_before_inspect"] == False


class TestInputValidation:
    def test_missing_required_column_raises(self):
        bad = pd.DataFrame([{"repair_id":"R1","claim_id":"C1"}])
        with pytest.raises(ValueError, match="quoted_amount"):
            repair_engine.run(bad, config=CFG)
