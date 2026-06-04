"""tests/test_risk_score.py — The Paper Claim"""
import sys, os, pytest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import risk_score


def make_claims(*claim_ids):
    return pd.DataFrame([{
        "claim_id":       cid,
        "policy_id":      "POL-0000001",
        "claim_type":     "accident",
        "claimed_amount": 50000.0,
        "status":         "open",
    } for cid in claim_ids])


def make_module(claim_id, col_name, score):
    return pd.DataFrame([{"claim_id": claim_id, col_name: score}])


class TestCompositeScore:
    def test_all_zero_gives_zero(self):
        claims = make_claims("CLM-00000001")
        r = risk_score.run(
            make_module("CLM-00000001","inception_risk_score",  0),
            make_module("CLM-00000001","claimant_risk_score",   0),
            make_module("CLM-00000001","repair_risk_score",     0),
            make_module("CLM-00000001","temporal_risk_score",   0),
            claims,
        )
        assert r.iloc[0]["composite_risk_score"] == pytest.approx(0.0, abs=0.1)

    def test_all_hundred_gives_hundred(self):
        claims = make_claims("CLM-00000001")
        r = risk_score.run(
            make_module("CLM-00000001","inception_risk_score",  100),
            make_module("CLM-00000001","claimant_risk_score",   100),
            make_module("CLM-00000001","repair_risk_score",     100),
            make_module("CLM-00000001","temporal_risk_score",   100),
            claims,
        )
        assert r.iloc[0]["composite_risk_score"] == pytest.approx(100.0, abs=0.1)

    def test_weights_sum_to_one(self):
        w = risk_score.DEFAULT_CONFIG["weights"]
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)

    def test_inception_dominant_weight(self):
        # inception=100, rest=0 → composite ≈ 0.35 × 100 = 35
        claims = make_claims("CLM-00000001")
        r = risk_score.run(
            make_module("CLM-00000001","inception_risk_score",  100),
            make_module("CLM-00000001","claimant_risk_score",   0),
            make_module("CLM-00000001","repair_risk_score",     0),
            make_module("CLM-00000001","temporal_risk_score",   0),
            claims,
        )
        composite = r.iloc[0]["composite_risk_score"]
        assert 30 < composite < 40

    def test_missing_module_defaults_to_zero(self):
        """Engine gracefully handles None module output."""
        claims = make_claims("CLM-00000001")
        r = risk_score.run(
            None,  # inception absent
            make_module("CLM-00000001","claimant_risk_score",  50),
            None,  # repair absent
            None,  # temporal absent
            claims,
        )
        # Only claimant contributes: 0.25 × 50 = 12.5
        composite = r.iloc[0]["composite_risk_score"]
        assert 10 < composite < 16


class TestTierClassification:
    def test_tiers(self):
        t = risk_score.DEFAULT_CONFIG["thresholds"]
        assert risk_score._classify(10, t) == "low"
        assert risk_score._classify(50, t) == "medium"
        assert risk_score._classify(75, t) == "high"
        assert risk_score._classify(92, t) == "critical"

    def test_boundary_medium(self):
        t = risk_score.DEFAULT_CONFIG["thresholds"]
        assert risk_score._classify(50, t) == "medium"

    def test_boundary_high(self):
        t = risk_score.DEFAULT_CONFIG["thresholds"]
        assert risk_score._classify(70, t) == "high"


class TestSIUReferral:
    def test_high_score_gets_siu_flag(self):
        claims = make_claims("CLM-00000001")
        r = risk_score.run(
            make_module("CLM-00000001","inception_risk_score",  100),
            make_module("CLM-00000001","claimant_risk_score",   100),
            make_module("CLM-00000001","repair_risk_score",     100),
            make_module("CLM-00000001","temporal_risk_score",   100),
            claims, config={"siu_referral_threshold": 70,
                            "weights": risk_score.DEFAULT_CONFIG["weights"],
                            "thresholds": risk_score.DEFAULT_CONFIG["thresholds"]},
        )
        assert r.iloc[0]["siu_referred"] == True

    def test_low_score_no_siu(self):
        claims = make_claims("CLM-00000001")
        r = risk_score.run(
            make_module("CLM-00000001","inception_risk_score",  5),
            make_module("CLM-00000001","claimant_risk_score",   0),
            make_module("CLM-00000001","repair_risk_score",     0),
            make_module("CLM-00000001","temporal_risk_score",   0),
            claims,
        )
        assert r.iloc[0]["siu_referred"] == False


class TestEvaluation:
    def test_perfect_detection(self):
        """Ground truth keyed to claim_id (not policy_id)."""
        scores = pd.DataFrame([
            {"claim_id":"CLM-00000001","composite_risk_score":90,"siu_referred":True},
            {"claim_id":"CLM-00000002","composite_risk_score":10,"siu_referred":False},
        ])
        # Ground truth uses claim_id
        gt = {"CLM-00000001": {"short_inception","staged_accident"}}
        m  = risk_score.evaluate(scores, gt, threshold=50)
        assert m["precision"]     == 1.0
        assert m["recall"]        == 1.0
        assert m["f1"]            == 1.0
        assert m["true_positives"] == 1
        assert m["false_positives"]== 0

    def test_false_negative_reduces_recall(self):
        scores = pd.DataFrame([
            {"claim_id":"CLM-00000001","composite_risk_score":20},
        ])
        gt = {"CLM-00000001": {"short_inception"}}
        m  = risk_score.evaluate(scores, gt, threshold=50)
        assert m["recall"]         == 0.0
        assert m["false_negatives"] == 1

    def test_false_positive_reduces_precision(self):
        scores = pd.DataFrame([
            {"claim_id":"CLM-00000001","composite_risk_score":80},
            {"claim_id":"CLM-00000002","composite_risk_score":80},
        ])
        gt = {"CLM-00000001": {"repair_inflation"}}
        m  = risk_score.evaluate(scores, gt, threshold=50)
        assert m["precision"]      < 1.0
        assert m["false_positives"] == 1

    def test_empty_ground_truth_returns_empty(self):
        scores = pd.DataFrame([{"claim_id":"CLM-00000001","composite_risk_score":80}])
        assert risk_score.evaluate(scores, {}) == {}
