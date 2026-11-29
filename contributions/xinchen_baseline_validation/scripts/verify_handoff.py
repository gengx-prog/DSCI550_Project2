"""Verify this handoff without network access or third-party Python packages."""

import csv
import hashlib
import json
import math
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean, pstdev


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
MODELS = ("b0_small", "fixed_all_features", "trailing_tree_25")


def rows(name):
    with (EVIDENCE / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def close(actual, expected, label):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{label}: {actual} vs {expected}")


def verify():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        content = (ROOT / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"File hash mismatch: {name}")

    weekly = rows("shared_weekly_corr.csv")
    dates = [r["date"] for r in weekly]
    expected = [(date(2023, 1, 6) + timedelta(weeks=n)).isoformat() for n in range(187)]
    if dates != expected or sum(int(r["stock_count"]) for r in weekly) != 1_261_556:
        raise ValueError("Unexpected date or stock coverage")

    for row in rows("annual_and_overall_corr.csv"):
        model, metric = row["model"], row["metric"].lower()
        if model not in MODELS or metric not in ("corr", "ncorr"):
            raise ValueError(f"Unexpected series {model} {metric}")
        block = [r for r in weekly if row["first_date"] <= r["date"] <= row["last_date"]]
        values = [float(r[f"{model}_{metric}"]) for r in block]
        close(fmean(values), row["mean"], "mean")
        close(pstdev(values), row["std_ddof0"], "SD")
        close(len(values), row["weeks"], "weeks")

    for row in rows("paired_corr_differences.csv"):
        block = [r for r in weekly if row["first_date"] <= r["date"] <= row["last_date"]]
        suffix = row["metric"].lower()
        gaps = [float(r[f"{row['model']}_{suffix}"]) - float(r[f"{row['reference']}_{suffix}"]) for r in block]
        close(fmean(gaps), row["mean_delta"], "paired gain")
        close(sum(g > 0 for g in gaps), row["wins"], "weekly wins")
        close(sum(g < 0 for g in gaps), row["losses"], "weekly losses")

    replay = rows("b0_reconciliation_weekly.csv")
    if [r["date"] for r in replay] != dates:
        raise ValueError("B0 replay dates differ from the comparison")
    for live, recorded in zip(weekly, replay):
        close(live["b0_small_corr"], recorded["xinchen_refit"], "refitted daily CORR")
        close(recorded["team_with_xinchen_feature_seed"], recorded["xinchen_published_corr"], "seed swap")
        close(recorded["xinchen_with_team_feature_seed"], recorded["team_published_corr"], "reverse seed swap")
    audit = json.loads((EVIDENCE / "b0_reconciliation.json").read_text(encoding="utf-8"))
    self_check = audit["prediction_checks"]["xinchen_refit_vs_xinchen_archived"]
    if self_check["exactly_equal_predictions"] != 1_261_556 or self_check["max_absolute_prediction_difference"] != 0:
        raise ValueError("Archived B0 reproduction failed")
    receipts = json.loads((EVIDENCE / "round1409_receipts.json").read_text(encoding="utf-8"))
    if {r["model"] for r in receipts["slots"]} != {"JACKIE_GENG", "JACKIE_GENG_BASELINE"}:
        raise ValueError("Unexpected round 1409 slots")
    for r in receipts["slots"]:
        if (r["submitted"], r["accepted"], r["unique_tickers"]) != (7030,7030,7030):
            raise ValueError("Round 1409 coverage mismatch")
    print("Verified handoff hashes, 187 weeks, all annual summaries and paired results, B0 replays and round 1409 receipt counts.")


if __name__ == "__main__":
    verify()
