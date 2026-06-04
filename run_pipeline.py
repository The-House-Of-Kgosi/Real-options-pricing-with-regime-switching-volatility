"""
run_pipeline.py — The Paper Claim
End-to-end insurance fraud detection pipeline.

Fixes applied:
  - logging throughout instead of bare print()
  - Try/except around each engine so partial results are preserved on failure
  - policies_df no longer passed to risk_score.run()
  - Ground truth evaluation uses claim_id keys (matches simulate_data)
  - Configurable DATA_DIR via environment variable

Usage:
    python run_pipeline.py
    python run_pipeline.py --no-dashboard
    python run_pipeline.py --eval-threshold 40
    PAPER_CLAIM_DATA_DIR=/mnt/data/raw python run_pipeline.py
"""

import argparse
import json
import logging
import os
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

CONFIG = {
    "inception": {
        "short_inception_days":    30,
        "medium_inception_days":   90,
        "premium_ratio_threshold": 0.5,
        "repeat_policy_count":     3,
    },
    "claimant": {
        "repeat_claimant_threshold": 2,
        "high_prior_claims":         3,
        "many_third_parties":        3,
        "fraud_shop_concentration":  0.4,
    },
    "repair": {
        "labour_rate_benchmark_max": 850.0,
        "shop_freq_z_threshold":     2.0,
    },
    "temporal": {
        "chi_square_p_threshold":    0.05,
        "after_hours_report_start":  22,
        "after_hours_report_end":    5,
        "month_end_day_threshold":   28,
    },
    "risk": {
        "weights": {
            "inception": 0.35,
            "claimant":  0.25,
            "repair":    0.25,
            "temporal":  0.15,
        },
        "thresholds": {"low":25,"medium":50,"high":70,"critical":88},
        "siu_referral_threshold": 70,
    },
}


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run(build_dashboard: bool = True, eval_threshold: float = 40.0):
    t0 = time.time()
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

    import ingest
    import inception_engine
    import claimant_engine
    import repair_engine
    import temporal_engine
    import risk_score

    _banner("THE PAPER CLAIM — Fraud Detection Pipeline")

    # ── Load data ──────────────────────────────────────────────────────────
    logger.info("Loading data...")
    try:
        data = ingest.load_all()
    except SystemExit:
        logger.error("Data load failed. Run simulate_data.py first.")
        return

    policies  = data["policies"]
    claims    = data["claims"]
    claimants = data["claimants"]
    repairs   = data["repairs"]
    logger.info("Policies: %d | Claims: %d | Claimants: %d | Repairs: %d",
                len(policies), len(claims), len(claimants), len(repairs))

    # ── Engine runs — each wrapped so one failure doesn't kill the pipeline ─
    inc = _run_engine(
        "Inception proximity engine",
        lambda: inception_engine.run(claims, policies, config=CONFIG["inception"]),
        "data/processed/inception_flags.csv",
    )

    clt = _run_engine(
        "Claimant network engine",
        lambda: claimant_engine.run(claimants, claims, repairs, config=CONFIG["claimant"]),
        "data/processed/claimant_flags.csv",
    )

    rep = _run_engine(
        "Repair & quantum engine",
        lambda: repair_engine.run(repairs, config=CONFIG["repair"]),
        "data/processed/repair_flags.csv",
    )

    tmp = _run_engine(
        "Temporal pattern engine",
        lambda: temporal_engine.run(claims, config=CONFIG["temporal"]),
        "data/processed/temporal_flags.csv",
    )

    # ── Risk scoring ───────────────────────────────────────────────────────
    logger.info("Computing composite risk scores...")
    try:
        scores = risk_score.run(
            inc, clt, rep, tmp,
            claims,
            config=CONFIG["risk"],
        )
        _save(scores, "data/processed/risk_scores.csv")

        # SIU referral queue
        siu_queue = scores[scores["siu_referred"] == True].copy()
        _save(siu_queue, "data/processed/siu_queue.csv")
    except Exception as exc:
        logger.exception("Risk scoring failed: %s", exc)
        return

    # ── Summary ────────────────────────────────────────────────────────────
    s = risk_score.portfolio_summary(scores)
    logger.info("─── Portfolio Summary ───────────────────────────")
    logger.info("  Total claims:   %d", s["total_claims"])
    logger.info("  Critical:       %d", s["critical"])
    logger.info("  High:           %d", s["high"])
    logger.info("  Medium:         %d", s["medium"])
    logger.info("  Low:            %d", s["low"])
    logger.info("  SIU referred:   %d", s["siu_referred"])
    logger.info("  Avg score:      %.1f", s["avg_score"])
    logger.info("  Top claim:      %s", s["top_claim"])

    # ── Evaluation ─────────────────────────────────────────────────────────
    gt = ingest.load_ground_truth()
    if gt:
        logger.info("Evaluating against ground truth (threshold=%.0f)...", eval_threshold)
        m = risk_score.evaluate(scores, gt, threshold=eval_threshold)
        logger.info("  Fraud claims:    %d", m["fraud_claims"])
        logger.info("  Flagged:         %d", m["flagged"])
        logger.info("  Precision:       %.3f", m["precision"])
        logger.info("  Recall:          %.3f", m["recall"])
        logger.info("  F1:              %.3f", m["f1"])
        logger.info("  TP:%d  FP:%d  FN:%d", m["true_positives"],
                    m["false_positives"], m["false_negatives"])

    if build_dashboard:
        logger.info("Building dashboard...")
        try:
            _build_dashboard(scores, s)
            logger.info("  dashboard/index.html")
        except Exception as exc:
            logger.exception("Dashboard build failed: %s", exc)

    logger.info("Pipeline complete in %.1fs", time.time() - t0)


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

def _build_dashboard(scores, s):
    os.makedirs("dashboard", exist_ok=True)

    tier_counts   = [s["critical"], s["high"], s["medium"], s["low"]]
    buckets       = [f"{i}–{i+10}" for i in range(0, 100, 10)]
    bucket_counts = [
        int(((scores["composite_risk_score"] >= i) &
             (scores["composite_risk_score"] < i + 10)).sum())
        for i in range(0, 100, 10)
    ]

    top10      = scores.head(10)
    top_ids    = top10["claim_id"].tolist()
    top_scores = top10["composite_risk_score"].tolist()
    top_tiers  = top10["risk_tier"].tolist()
    CMAP = {"critical":"#e05252","high":"#d4933a","medium":"#4a9fd4","low":"#3aad6e"}

    table_rows = ""
    for _, r in scores.head(20).iterrows():
        tc  = f"tier-{r.get('risk_tier','low')}"
        siu = "⚑" if r.get("siu_referred") else ""
        table_rows += f"""<tr>
          <td class="rank">#{int(r.get('rank',0))}</td>
          <td class="mono">{r['claim_id']}</td>
          <td class="mono">{r['policy_id']}</td>
          <td>{r.get('claim_type','')}</td>
          <td>R {r.get('claimed_amount',0):,.0f}</td>
          <td>{r.get('inception_risk_score',0):.0f}</td>
          <td>{r.get('claimant_risk_score',0):.0f}</td>
          <td>{r.get('repair_risk_score',0):.0f}</td>
          <td>{r.get('temporal_risk_score',0):.0f}</td>
          <td><strong>{r.get('composite_risk_score',0):.0f}</strong></td>
          <td><span class="tier-badge {tc}">{r.get('risk_tier','').upper()}</span></td>
          <td class="siu">{siu}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>The Paper Claim — SIU Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<style>
:root{{--bg:#090d12;--surface:#101820;--border:#1b2d3e;--text:#cee0f0;--muted:#4a6882;--gold:#C9A84C;}}
*{{box-sizing:border-box;margin:0;padding:0;}}
body{{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:14px;}}
.hdr{{background:var(--surface);border-bottom:1px solid var(--border);padding:26px 34px;display:flex;justify-content:space-between;}}
.hdr h1{{font-size:22px;font-weight:600;}} .hdr h1 span{{color:var(--gold);}}
.hdr p{{color:var(--muted);font-size:12px;margin-top:6px;max-width:520px;line-height:1.6;}}
.meta{{font-size:11px;color:var(--muted);text-align:right;line-height:2;}}
.wrap{{max-width:1400px;margin:0 auto;padding:26px 34px;}}
.lbl{{font-size:10px;font-weight:600;letter-spacing:.1em;color:var(--muted);text-transform:uppercase;margin-bottom:10px;}}
.grid6{{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:22px;}}
.met{{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:14px 16px;}}
.mval{{font-size:22px;font-weight:600;margin-top:6px;}}
.red{{color:#e05252;}} .amb{{color:#d4933a;}} .blu{{color:#4a9fd4;}} .gld{{color:var(--gold);}}
.charts{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-bottom:22px;}}
.card{{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:20px;}}
table{{width:100%;border-collapse:collapse;font-size:12px;}}
th{{font-size:10px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);padding:8px 10px;text-align:left;border-bottom:1px solid var(--border);font-weight:500;white-space:nowrap;}}
td{{padding:9px 10px;border-bottom:1px solid rgba(27,45,62,.6);}}
tr:hover td{{background:rgba(255,255,255,.02);}}
.rank{{color:var(--muted);font-size:11px;}} .mono{{font-family:monospace;color:var(--gold);font-size:11px;}}
.tier-badge{{font-size:10px;font-weight:600;padding:2px 7px;border-radius:4px;}}
.tier-critical{{background:rgba(224,82,82,.18);color:#e05252;}}
.tier-high{{background:rgba(212,147,58,.18);color:#d4933a;}}
.tier-medium{{background:rgba(74,159,212,.18);color:#4a9fd4;}}
.tier-low{{background:rgba(58,173,110,.18);color:#3aad6e;}}
.siu{{color:#e05252;font-size:14px;font-weight:700;}}
footer{{text-align:center;padding:24px;color:var(--muted);font-size:11px;border-top:1px solid var(--border);margin-top:8px;}}
</style></head><body>
<div class="hdr">
  <div><h1>The <span>Paper Claim</span></h1>
  <p>Insurance fraud detection — inception proximity, claimant networks, repair inflation, and temporal anomaly analysis. ⚑ = SIU referral recommended.</p></div>
  <div class="meta"><div>KM Mokoena · The House of Kgosi</div><div>github.com/The-House-Of-Kgosi</div><div>South Africa · ASISA Context</div></div>
</div>
<div class="wrap">
  <div class="grid6">
    <div class="met"><div class="lbl">Total claims</div><div class="mval">{s['total_claims']}</div></div>
    <div class="met"><div class="lbl">Critical</div><div class="mval red">{s['critical']}</div></div>
    <div class="met"><div class="lbl">High risk</div><div class="mval amb">{s['high']}</div></div>
    <div class="met"><div class="lbl">Medium</div><div class="mval blu">{s['medium']}</div></div>
    <div class="met"><div class="lbl">SIU referrals</div><div class="mval red">{s['siu_referred']}</div></div>
    <div class="met"><div class="lbl">Top claim</div><div class="mval gld" style="font-size:13px;margin-top:9px">{s['top_claim'] or '—'}</div></div>
  </div>
  <div class="charts">
    <div class="card"><div class="lbl">Risk tiers</div><canvas id="tc" height="190"></canvas></div>
    <div class="card"><div class="lbl">Score distribution</div><canvas id="dc" height="190"></canvas></div>
    <div class="card"><div class="lbl">Top 10 claims</div><canvas id="bc" height="190"></canvas></div>
  </div>
  <div class="card"><div class="lbl" style="margin-bottom:14px">SIU referral queue — top 20 claims</div>
  <div style="overflow-x:auto"><table>
    <thead><tr><th>Rank</th><th>Claim</th><th>Policy</th><th>Type</th><th>Amount</th>
    <th>Inception</th><th>Claimant</th><th>Repair</th><th>Temporal</th><th>Composite</th><th>Tier</th><th>SIU</th></tr></thead>
    <tbody>{table_rows}</tbody>
  </table></div></div>
</div>
<footer>The Paper Claim · KM Mokoena · github.com/The-House-Of-Kgosi · MIT</footer>
<script>
new Chart(document.getElementById('tc'),{{type:'doughnut',data:{{labels:['Critical','High','Medium','Low'],
datasets:[{{data:{json.dumps(tier_counts)},backgroundColor:['#e05252','#d4933a','#4a9fd4','#3aad6e'],borderWidth:0}}]}},
options:{{plugins:{{legend:{{labels:{{color:'#4a6882',font:{{size:11}}}}}}}},cutout:'62%'}}}});
new Chart(document.getElementById('dc'),{{type:'bar',data:{{labels:{json.dumps(buckets)},
datasets:[{{data:{json.dumps(bucket_counts)},backgroundColor:'#C9A84C',borderRadius:4}}]}},
options:{{plugins:{{legend:{{display:false}}}},scales:{{x:{{ticks:{{color:'#4a6882',font:{{size:10}}}},grid:{{color:'#1b2d3e'}}}},y:{{ticks:{{color:'#4a6882'}},grid:{{color:'#1b2d3e'}}}}}}}}}});
new Chart(document.getElementById('bc'),{{type:'bar',data:{{labels:{json.dumps([s[:10] for s in top_ids])},
datasets:[{{data:{json.dumps(top_scores)},backgroundColor:{json.dumps([CMAP.get(t,'#4a9fd4') for t in top_tiers])},borderRadius:4}}]}},
options:{{plugins:{{legend:{{display:false}}}},scales:{{x:{{ticks:{{color:'#4a6882',font:{{size:10}}}},grid:{{color:'#1b2d3e'}}}},y:{{ticks:{{color:'#4a6882'}},grid:{{color:'#1b2d3e'}},max:100}}}}}}}});
</script></body></html>"""

    with open("dashboard/index.html", "w", encoding="utf-8") as f:
        f.write(html)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_engine(name: str, fn, save_path: str):
    """Run one engine with error handling; return result or empty DataFrame."""
    logger.info("Running %s...", name)
    try:
        result = fn()
        _save(result, save_path)
        return result
    except Exception as exc:
        logger.exception("%s failed: %s — continuing with empty result", name, exc)
        return None


def _banner(t):
    logger.info("=" * 60)
    logger.info("  %s", t)
    logger.info("=" * 60)


def _save(df, path):
    if df is None or (hasattr(df, "empty") and df.empty):
        logger.warning("No data to save: %s", path)
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("  Saved: %s (%d rows)", path, len(df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The Paper Claim — pipeline runner")
    parser.add_argument("--no-dashboard",   action="store_true")
    parser.add_argument("--eval-threshold", type=float, default=40.0)
    args = parser.parse_args()
    run(build_dashboard=not args.no_dashboard, eval_threshold=args.eval_threshold)
