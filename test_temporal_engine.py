"""tests/test_temporal_engine.py — The Paper Claim"""
import sys, os, pytest
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import temporal_engine

CFG = {
    "chi_square_p_threshold":    0.05,
    "after_hours_report_start":  22,
    "after_hours_report_end":    5,
    "month_end_day_threshold":   28,
}


def make_claim(claim_id, incident_date, report_date):
    return {
        "claim_id":       claim_id,
        "policy_id":      "POL-0000001",
        "incident_date":  incident_date,
        "report_date":    report_date,
        "claim_type":     "accident",
        "claimed_amount": 25000.0,
        "days_to_inception": 60,
    }


class TestReportBeforeIncident:
    def test_report_before_incident_flagged(self):
        df = pd.DataFrame([make_claim(
            "CLM-01",
            incident_date=datetime(2024, 3, 15, 10, 0),
            report_date  =datetime(2024, 3, 12,  9, 0),  # 3 days BEFORE incident
        )])
        r = temporal_engine.run(df, config=CFG)
        assert r.iloc[0]["flag_report_before_incident"] == True

    def test_report_after_incident_not_flagged(self):
        df = pd.DataFrame([make_claim(
            "CLM-01",
            incident_date=datetime(2024, 3, 10),
            report_date  =datetime(2024, 3, 12),
        )])
        r = temporal_engine.run(df, config=CFG)
        assert r.iloc[0]["flag_report_before_incident"] == False

    def test_same_day_report_not_flagged(self):
        base = datetime(2024, 3, 10, 14, 0)
        df = pd.DataFrame([make_claim("CLM-01", incident_date=base, report_date=base)])
        r  = temporal_engine.run(df, config=CFG)
        assert r.iloc[0]["flag_report_before_incident"] == False


class TestAfterHoursReport:
    def test_midnight_report_flagged(self):
        df = pd.DataFrame([make_claim(
            "CLM-01",
            incident_date=datetime(2024, 3, 10, 23, 30),
            report_date  =datetime(2024, 3, 10, 23, 30),
        )])
        r = temporal_engine.run(df, config=CFG)
        assert r.iloc[0]["flag_after_hours_report"] == True

    def test_3am_report_flagged(self):
        df = pd.DataFrame([make_claim(
            "CLM-01",
            incident_date=datetime(2024, 3, 10,  3,  0),
            report_date  =datetime(2024, 3, 10,  3,  0),
        )])
        r = temporal_engine.run(df, config=CFG)
        assert r.iloc[0]["flag_after_hours_report"] == True

    def test_business_hours_not_flagged(self):
        df = pd.DataFrame([make_claim(
            "CLM-01",
            incident_date=datetime(2024, 3, 10, 10, 0),
            report_date  =datetime(2024, 3, 10, 10, 0),
        )])
        r = temporal_engine.run(df, config=CFG)
        assert r.iloc[0]["flag_after_hours_report"] == False

    def test_boundary_22h_is_after_hours(self):
        df = pd.DataFrame([make_claim(
            "CLM-01",
            incident_date=datetime(2024, 3, 10, 22, 0),
            report_date  =datetime(2024, 3, 10, 22, 0),
        )])
        r = temporal_engine.run(df, config=CFG)
        assert r.iloc[0]["flag_after_hours_report"] == True


class TestMonthEndClustering:
    def test_day_28_flagged(self):
        df = pd.DataFrame([make_claim(
            "CLM-01",
            incident_date=datetime(2024, 3, 28),
            report_date  =datetime(2024, 3, 29),
        )])
        r = temporal_engine.run(df, config=CFG)
        assert r.iloc[0]["flag_month_end_cluster"] == True

    def test_day_31_flagged(self):
        df = pd.DataFrame([make_claim(
            "CLM-01",
            incident_date=datetime(2024, 1, 31),
            report_date  =datetime(2024, 2,  1),
        )])
        r = temporal_engine.run(df, config=CFG)
        assert r.iloc[0]["flag_month_end_cluster"] == True

    def test_day_15_not_flagged(self):
        df = pd.DataFrame([make_claim(
            "CLM-01",
            incident_date=datetime(2024, 3, 15),
            report_date  =datetime(2024, 3, 16),
        )])
        r = temporal_engine.run(df, config=CFG)
        assert r.iloc[0]["flag_month_end_cluster"] == False


class TestInputValidation:
    def test_missing_report_date_raises(self):
        bad = pd.DataFrame([{"claim_id":"CLM-01","incident_date":datetime(2024,3,10)}])
        with pytest.raises(ValueError, match="report_date"):
            temporal_engine.run(bad, config=CFG)
