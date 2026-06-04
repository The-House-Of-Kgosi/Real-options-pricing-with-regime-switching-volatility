"""tests/test_claimant_engine.py — The Paper Claim"""
import sys, os, pytest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import claimant_engine

CFG = {
    "repeat_claimant_threshold": 2,
    "high_prior_claims": 3,
    "many_third_parties": 3,
    "fraud_shop_concentration": 0.4,
}


def make_claimant(claimant_id, claim_id, id_number, address,
                  role="first_party", prior_claims=0):
    return {
        "claimant_id": claimant_id, "claim_id": claim_id,
        "id_number": id_number, "full_name": "Test Person",
        "address": address, "phone": "0110000000",
        "email": "test@test.com", "role": role,
        "prior_claims": prior_claims,
    }


def make_claims_df(*claim_ids):
    return pd.DataFrame([{"claim_id": cid} for cid in claim_ids])


class TestRepeatClaimant:
    def test_same_id_on_two_claims_flagged(self):
        rows = [
            make_claimant("CLT-01","CLM-01","SA111111111","1 Test St"),
            make_claimant("CLT-02","CLM-02","SA111111111","2 Other St"),  # Same ID
        ]
        df     = pd.DataFrame(rows)
        claims = make_claims_df("CLM-01","CLM-02")
        result = claimant_engine.run(df, claims, config=CFG)
        for _, r in result.iterrows():
            assert r["flag_repeat_claimant"] == True

    def test_unique_ids_not_flagged(self):
        rows = [
            make_claimant("CLT-01","CLM-01","SA111111111","1 Test St"),
            make_claimant("CLT-02","CLM-02","SA222222222","2 Other St"),
        ]
        df     = pd.DataFrame(rows)
        claims = make_claims_df("CLM-01","CLM-02")
        result = claimant_engine.run(df, claims, config=CFG)
        for _, r in result.iterrows():
            assert r["flag_repeat_claimant"] == False


class TestSharedAddress:
    def test_two_claimants_same_address_on_one_claim_flagged(self):
        rows = [
            make_claimant("CLT-01","CLM-01","SA111","42 Fraud Lane"),
            make_claimant("CLT-02","CLM-01","SA222","42 Fraud Lane", role="third_party"),
        ]
        df     = pd.DataFrame(rows)
        claims = make_claims_df("CLM-01")
        result = claimant_engine.run(df, claims, config=CFG)
        row    = result[result["claim_id"]=="CLM-01"]
        assert row["flag_shared_address"].values[0] == True

    def test_two_claimants_different_addresses_not_flagged(self):
        rows = [
            make_claimant("CLT-01","CLM-01","SA111","42 Honest Ave"),
            make_claimant("CLT-02","CLM-01","SA222","99 Legit Rd", role="third_party"),
        ]
        df     = pd.DataFrame(rows)
        claims = make_claims_df("CLM-01")
        result = claimant_engine.run(df, claims, config=CFG)
        row    = result[result["claim_id"]=="CLM-01"]
        assert row["flag_shared_address"].values[0] == False


class TestHighPriorClaims:
    def test_above_threshold_flagged(self):
        rows = [make_claimant("CLT-01","CLM-01","SA111","1 Test St", prior_claims=4)]
        df     = pd.DataFrame(rows)
        claims = make_claims_df("CLM-01")
        result = claimant_engine.run(df, claims, config=CFG)
        assert result.iloc[0]["flag_high_prior_claims"] == True

    def test_below_threshold_not_flagged(self):
        rows = [make_claimant("CLT-01","CLM-01","SA111","1 Test St", prior_claims=1)]
        df     = pd.DataFrame(rows)
        claims = make_claims_df("CLM-01")
        result = claimant_engine.run(df, claims, config=CFG)
        assert result.iloc[0]["flag_high_prior_claims"] == False


class TestManyThirdParties:
    def test_three_third_parties_flagged(self):
        rows = [
            make_claimant("CLT-01","CLM-01","SA100","1 St",role="first_party"),
            make_claimant("CLT-02","CLM-01","SA200","2 St",role="third_party"),
            make_claimant("CLT-03","CLM-01","SA300","3 St",role="third_party"),
            make_claimant("CLT-04","CLM-01","SA400","4 St",role="third_party"),
        ]
        df     = pd.DataFrame(rows)
        claims = make_claims_df("CLM-01")
        result = claimant_engine.run(df, claims, config=CFG)
        assert result.iloc[0]["flag_many_third_parties"] == True

    def test_one_third_party_not_flagged(self):
        rows = [
            make_claimant("CLT-01","CLM-01","SA100","1 St",role="first_party"),
            make_claimant("CLT-02","CLM-01","SA200","2 St",role="third_party"),
        ]
        df     = pd.DataFrame(rows)
        claims = make_claims_df("CLM-01")
        result = claimant_engine.run(df, claims, config=CFG)
        assert result.iloc[0]["flag_many_third_parties"] == False


class TestShopConcentration:
    def test_single_shop_dominates_flagged(self):
        # Claimant with 5 claims, all to same shop
        rows = [make_claimant(f"CLT-{i:02d}", f"CLM-{i:02d}", "SA111", "1 St")
                for i in range(5)]
        repairs = pd.DataFrame([
            {"repair_id": f"REP-{i:02d}", "claim_id": f"CLM-{i:02d}",
             "shop_id": "SHOP-FRAUD", "shop_name": "Dodgy Panels"}
            for i in range(5)
        ])
        df     = pd.DataFrame(rows)
        claims = make_claims_df(*[f"CLM-{i:02d}" for i in range(5)])
        result = claimant_engine.run(df, claims, repairs_df=repairs, config=CFG)
        # All 5 claims go to same shop → 100% concentration → flag
        assert result["flag_shop_concentration"].any()

    def test_diverse_shops_not_flagged(self):
        rows = [make_claimant(f"CLT-{i:02d}", f"CLM-{i:02d}", "SA111", "1 St")
                for i in range(5)]
        repairs = pd.DataFrame([
            {"repair_id": f"REP-{i:02d}", "claim_id": f"CLM-{i:02d}",
             "shop_id": f"SHOP-{i:02d}", "shop_name": f"Shop {i}"}
            for i in range(5)
        ])
        df     = pd.DataFrame(rows)
        claims = make_claims_df(*[f"CLM-{i:02d}" for i in range(5)])
        result = claimant_engine.run(df, claims, repairs_df=repairs, config=CFG)
        assert not result["flag_shop_concentration"].any()
