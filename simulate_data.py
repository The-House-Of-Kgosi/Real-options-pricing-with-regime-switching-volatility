"""
simulate_data.py — The Paper Claim
Generates synthetic SA insurance data with seeded fraud patterns.

Fixes applied:
  - policy_map built once outside the claim loop (was O(n²))
  - Ground truth keyed to claim_id, not policy_id (matches evaluation logic)
  - repair_shops list built once, not inside loop

Usage:
    python simulate_data.py --policies 2000 --days 365 --fraud-rate 0.14
"""

import argparse
import csv
import os
import random
from datetime import datetime, timedelta

from faker import Faker

fake = Faker("en_ZA")
random.seed(42)

PRODUCT_TYPES  = ["motor", "home_contents", "commercial", "life"]
CLAIM_TYPES    = ["accident", "theft", "fire", "flood", "liability"]
CLAIM_STATUSES = ["open", "settled", "repudiated", "withdrawn"]
FRAUD_TYPES    = [
    "short_inception",
    "repeat_claimant",
    "repair_inflation",
    "staged_accident",
    "temporal_anomaly",
]
SA_CITIES = ["Johannesburg", "Pretoria", "Cape Town", "Durban",
             "Port Elizabeth", "Bloemfontein", "East London"]

REPAIR_SHOPS = [
    f"{fake.last_name()} Panel Beaters & Spray" for _ in range(40)
]

FRAUD_SHOP_ID   = "SHOP-FRAUD-001"
FRAUD_SHOP_NAME = "Speedy Panels & Paint"

# Shared pools for repeat-claimant fraud rings (built once)
SHARED_ID_POOL      = [f"SA{random.randint(6000000000000, 9999999999999)}" for _ in range(20)]
SHARED_ADDRESS_POOL = [
    f"{random.randint(1, 50)} {fake.street_name()}, Johannesburg"
    for _ in range(10)
]


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

def generate_policies(n, start_date, n_days):
    policies = []
    for i in range(n):
        product   = random.choices(PRODUCT_TYPES, weights=[55, 25, 15, 5])[0]
        inception = start_date - timedelta(days=random.randint(0, n_days))
        premium   = round(random.uniform(350, 4500), 2)
        policies.append({
            "policy_id":        f"POL-{i+1:07d}",
            "policyholder_id":  f"PH-{i+1:06d}",
            "product_type":     product,
            "inception_date":   inception.strftime("%Y-%m-%d"),
            "expiry_date":      (inception + timedelta(days=365)).strftime("%Y-%m-%d"),
            "premium_monthly":  premium,
            "sum_insured":      round(premium * random.uniform(80, 300), 2),
            "risk_address":     f"{random.randint(1, 999)} {fake.street_name()}, {random.choice(SA_CITIES)}",
            "broker_id":        f"BRK-{random.randint(1, 50):04d}",
            "status":           random.choices(["active","lapsed","cancelled"], weights=[80,15,5])[0],
        })
    return policies


def assign_fraud(policies, fraud_rate):
    n         = int(len(policies) * fraud_rate)
    fraud_ids = random.sample([p["policy_id"] for p in policies], n)
    return {pid: random.sample(FRAUD_TYPES, random.randint(1, 2)) for pid in fraud_ids}


def generate_claims(policies, fraud_map, start_date, n_days):
    """
    Returns (claims, claimants, repairs, claim_truth).
    claim_truth maps claim_id → set of fraud_types for evaluation.
    Ground truth is keyed to claim_id, not policy_id, so the evaluator
    can match flagged claims directly.
    """
    claims     = []
    claimants  = []
    repairs    = []
    claim_truth = {}       # claim_id → fraud_types

    claim_ctr    = 1
    claimant_ctr = 1
    repair_ctr   = 1

    # Build policy_map ONCE outside the loop
    policy_map = {p["policy_id"]: p for p in policies}

    for policy in policies:
        pid         = policy["policy_id"]
        fraud_types = fraud_map.get(pid, [])
        inception   = datetime.strptime(policy["inception_date"], "%Y-%m-%d")
        n_claims    = 1 if fraud_types else random.choices([0, 1, 2], [60, 35, 5])[0]

        for _ in range(n_claims):
            # Incident date
            if "short_inception" in fraud_types:
                days_after = random.randint(3, 25)
            else:
                days_after = random.randint(30, n_days)

            incident_dt = inception + timedelta(days=days_after)
            if incident_dt > start_date + timedelta(days=n_days):
                continue

            # Report date
            if "temporal_anomaly" in fraud_types and random.random() < 0.4:
                # Report BEFORE incident (key fraud signal)
                report_dt = incident_dt - timedelta(days=random.randint(1, 5))
            else:
                report_dt = incident_dt + timedelta(days=random.randint(1, 14))

            claim_type    = random.choice(CLAIM_TYPES)
            claimed       = round(
                random.uniform(5000, 450000) if fraud_types
                else random.uniform(2000, 200000),
                2
            )
            settled       = round(claimed * random.uniform(0.85, 1.0), 2) \
                            if random.random() > 0.3 else 0.0
            days_to_inc   = (incident_dt - inception).days

            cid = f"CLM-{claim_ctr:08d}"

            claims.append({
                "claim_id":          cid,
                "policy_id":         pid,
                "incident_date":     incident_dt.strftime("%Y-%m-%d"),
                "report_date":       report_dt.strftime("%Y-%m-%d"),
                "claim_type":        claim_type,
                "claimed_amount":    claimed,
                "settled_amount":    settled,
                "status":            random.choice(CLAIM_STATUSES),
                "assessor_id":       f"ASS-{random.randint(1, 30):04d}",
                "days_to_inception": days_to_inc,
            })

            # Record ground truth at claim level
            if fraud_types:
                claim_truth[cid] = set(fraud_types)

            # Claimants
            n_claimants = random.randint(2, 5) if "staged_accident" in fraud_types \
                          else random.randint(1, 2)

            for j in range(n_claimants):
                if "repeat_claimant" in fraud_types:
                    id_num  = random.choice(SHARED_ID_POOL)
                    address = random.choice(SHARED_ADDRESS_POOL)
                    prior   = random.randint(2, 6)
                else:
                    id_num  = f"SA{random.randint(6000000000000, 9999999999999)}"
                    address = f"{random.randint(1, 999)} {fake.street_name()}, {random.choice(SA_CITIES)}"
                    prior   = random.choices([0, 1, 2, 3], [70, 20, 7, 3])[0]

                claimants.append({
                    "claimant_id":  f"CLT-{claimant_ctr:08d}",
                    "claim_id":     cid,
                    "id_number":    id_num,
                    "full_name":    fake.name(),
                    "address":      address,
                    "phone":        fake.phone_number(),
                    "email":        fake.email(),
                    "role":         "first_party" if j == 0 else "third_party",
                    "prior_claims": prior,
                })
                claimant_ctr += 1

            # Repairs
            if claim_type in ("accident", "theft") and random.random() > 0.2:
                if "repair_inflation" in fraud_types:
                    labour_h  = round(random.uniform(40, 120), 1)
                    labour_r  = round(random.uniform(950, 1800), 2)
                    parts     = round(claimed * random.uniform(0.5, 0.8), 2)
                    shop_id   = FRAUD_SHOP_ID
                    shop_name = FRAUD_SHOP_NAME
                    # Round-number quote (suspicious)
                    quoted    = round((parts + labour_h * labour_r) / 500) * 500
                    # Submit before inspection
                    insp_date = incident_dt + timedelta(days=random.randint(3, 10))
                    sub_date  = incident_dt + timedelta(days=random.randint(0, 2))
                else:
                    labour_h  = round(random.uniform(4, 40), 1)
                    labour_r  = round(random.uniform(450, 850), 2)
                    parts     = round(random.uniform(1000, claimed * 0.6), 2)
                    shop_id   = f"SHOP-{random.randint(1, 40):04d}"
                    shop_name = random.choice(REPAIR_SHOPS)
                    quoted    = round(parts + labour_h * labour_r, 2)
                    insp_date = incident_dt + timedelta(days=random.randint(2, 10))
                    sub_date  = insp_date + timedelta(days=random.randint(0, 5))

                repairs.append({
                    "repair_id":       f"REP-{repair_ctr:08d}",
                    "claim_id":        cid,
                    "shop_id":         shop_id,
                    "shop_name":       shop_name,
                    "quoted_amount":   quoted,
                    "parts_cost":      parts,
                    "labour_cost":     round(labour_h * labour_r, 2),
                    "labour_hours":    labour_h,
                    "labour_rate":     labour_r,
                    "submission_date": sub_date.strftime("%Y-%m-%d"),
                    "inspection_date": insp_date.strftime("%Y-%m-%d"),
                })
                repair_ctr += 1

            claim_ctr += 1

    return claims, claimants, repairs, claim_truth


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------

def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Written: {path} ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="The Paper Claim — data simulator")
    parser.add_argument("--policies",   type=int,   default=2000)
    parser.add_argument("--days",       type=int,   default=365)
    parser.add_argument("--fraud-rate", type=float, default=0.14)
    args = parser.parse_args()

    start = datetime(2023, 1, 1)
    print(f"\nThe Paper Claim — Data Simulator")
    print(f"Policies: {args.policies} | Days: {args.days} | Fraud rate: {args.fraud_rate:.0%}\n")

    print("Generating policies...")
    policies = generate_policies(args.policies, start, args.days)

    print("Assigning fraud labels...")
    fraud_map = assign_fraud(policies, args.fraud_rate)
    print(f"  Fraud policies: {len(fraud_map)}")

    print("Generating claims, claimants, repairs...")
    claims, claimants, repairs, claim_truth = generate_claims(
        policies, fraud_map, start, args.days
    )

    print("\nWriting CSV files...")
    write_csv("data/raw/policies.csv",  policies,  list(policies[0].keys()))
    write_csv("data/raw/claims.csv",    claims,    list(claims[0].keys()))
    write_csv("data/raw/claimants.csv", claimants, list(claimants[0].keys()))
    write_csv("data/raw/repairs.csv",   repairs,   list(repairs[0].keys()))

    # Ground truth keyed to claim_id for direct evaluation
    truth_rows = [
        {"claim_id": cid, "fraud_types": "|".join(sorted(types))}
        for cid, types in claim_truth.items()
    ]
    write_csv("data/raw/fraud_ground_truth.csv", truth_rows, ["claim_id", "fraud_types"])

    print(f"\nDone.")
    print(f"  Policies:    {len(policies)}")
    print(f"  Claims:      {len(claims)}")
    print(f"  Claimants:   {len(claimants)}")
    print(f"  Repairs:     {len(repairs)}")
    print(f"  Fraud claims:{len(claim_truth)}")


if __name__ == "__main__":
    main()
