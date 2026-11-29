"""Rebuild Xinchen Geng's weekly results using two commit-pinned public Git blobs.

Requires Python 3.10+, NumPy and Matplotlib. Run this script from any folder.
The optional --repo path points to a local clone of gengx-prog/DSCI550_Project2.
Otherwise, the two source CSVs are fetched directly from the public repository.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean, pstdev
from urllib.request import urlopen

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PACKAGE = Path(__file__).resolve().parents[1]
REPO = "gengx-prog/DSCI550_Project2"
COMMIT = "22a0b43b19bb3e403234c3e2d533a2a4aee29037"
SMALL_FILE = "XinchenGeng_1116baseline/results/xinchen_baseline_20261116_round1399_latest/per_date_metrics.csv"
PAIR_FILE = "reports/evidence/weekly_comparison.csv"
CHECKSUMS = {
    SMALL_FILE: "a75b2490bfb58679691fa1d6b74f7a7a5f6b5934ec823e408f27256c2ee55a6e",
    PAIR_FILE: "92b9082863fa07469eab0750a22154f4a60c4f8f901885521e9ea5972630c34e",
}
MODELS = ("b0_small", "fixed_all_features", "trailing_tree_25")
METRICS = ("corr", "ncorr")
PAIRS = (("fixed_all_features", "b0_small"), ("trailing_tree_25", "fixed_all_features"),
         ("trailing_tree_25", "b0_small"))
SEED = 20261122
REPLICATES = 2000


def read_csv_blob(path, repo):
    if repo is None:
        with urlopen(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{path}", timeout=60) as stream:
            raw = stream.read()
    else:
        raw = subprocess.check_output(["git", "-C", str(repo), "cat-file", "blob", f"{COMMIT}:{path}"])
    digest = hashlib.sha256(raw).hexdigest()
    if digest != CHECKSUMS[path]:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    source = {"url": f"https://github.com/{REPO}/blob/{COMMIT}/{path}", "sha256": digest,
              "git_blob_sha1": hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest(),
              "input_rows": len(rows)}
    return rows, source


def dated_rows(rows):
    keyed = {row["date"]: row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError("Duplicate source date")
    return keyed


def weekly_scores(repo):
    small, small_source = read_csv_blob(SMALL_FILE, repo)
    pair, pair_source = read_csv_blob(PAIR_FILE, repo)
    small = dated_rows([r for r in small if r["split"] == "holdout" and r["model"] == "B0_small_main"])
    pair = dated_rows(pair)
    dates = sorted(small.keys() & pair.keys())
    expected = [(date(2023, 1, 6) + timedelta(weeks=i)).isoformat() for i in range(189)]
    if dates != expected or set(small) != set(pair):
        raise ValueError("The two archives should cover the same 189 consecutive Fridays through 2026-08-14.")
    weekly = []
    for day in dates:
        count = int(small[day]["n_rows"])
        if count != int(pair[day]["stock_count"]) or count <= 0:
            raise ValueError(f"Source stock counts disagree on {day}")
        row = {"date": day, "stock_count": count}
        for metric in METRICS:
            row[f"b0_small_{metric}"] = float(small[day][metric.upper()])
            row[f"fixed_all_features_{metric}"] = float(pair[day][f"baseline_{metric}"])
            row[f"trailing_tree_25_{metric}"] = float(pair[day][f"main_{metric}"])
        if not all(-1 <= row[f"{model}_{metric}"] <= 1 for model in MODELS for metric in METRICS):
            raise ValueError(f"Invalid cross-sectional correlation on {day}")
        weekly.append(row)
    small_source["filters"] = {"split": "holdout", "model": "B0_small_main"}
    small_source["mappings"] = {"b0_small": ["CORR", "NCORR"], "stock_count": "n_rows"}
    pair_source["mappings"] = {"fixed_all_features": ["baseline_corr", "baseline_ncorr"],
                               "trailing_tree_25": ["main_corr", "main_ncorr"], "stock_count": "stock_count"}
    return weekly, [small_source, pair_source]


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def intervals(values):
    count = len(values)
    result = {}
    for block in (13, 26):
        rng = np.random.default_rng(SEED)
        starts = rng.integers(count, size=(REPLICATES, math.ceil(count / block)))
        offsets = (starts[:, :, None] + np.arange(block)) % count
        samples = np.asarray(values)[offsets.reshape(REPLICATES, -1)[:, :count]].mean(axis=1)
        low, high = np.quantile(samples, [0.025, 0.975])
        result.update({f"block{block}_p025": low, f"block{block}_p975": high})
    return result


def summarize(weekly):
    models, comparisons = [], []
    periods = {"all": weekly}
    for row in weekly:
        periods.setdefault(row["date"][:4], []).append(row)
    for period, rows in periods.items():
        scope = {"period": period, "first_date": rows[0]["date"], "last_date": rows[-1]["date"],
                 "weeks": len(rows), "stock_date_rows": sum(r["stock_count"] for r in rows)}
        for metric in METRICS:
            for model in MODELS:
                values = [r[f"{model}_{metric}"] for r in rows]
                worst = min(values)
                models.append({**scope, "metric": metric.upper(), "model": model, "mean": fmean(values),
                               "std_ddof0": pstdev(values), "weeks_above_zero": sum(x > 0 for x in values),
                               "worst_score": worst, "worst_score_date": rows[values.index(worst)]["date"]})
            for model, reference in PAIRS:
                delta = [r[f"{model}_{metric}"] - r[f"{reference}_{metric}"] for r in rows]
                worst, best = min(delta), max(delta)
                item = {**scope, "metric": metric.upper(), "model": model, "reference": reference,
                        "mean_delta": fmean(delta), "wins": sum(x > 0 for x in delta), "ties": delta.count(0),
                        "losses": sum(x < 0 for x in delta), "worst_delta": worst,
                        "worst_date": rows[delta.index(worst)]["date"], "best_delta": best,
                        "best_date": rows[delta.index(best)]["date"]}
                if period == "all":
                    item.update(intervals(delta))
                comparisons.append(item)
    return models, comparisons


def historical_figure(path, comparisons):
    data = [r for r in comparisons if r["metric"] == "CORR" and r["model"] == "trailing_tree_25"
            and r["reference"] == "fixed_all_features"]
    overall = next(r for r in data if r["period"] == "all")
    annual = [r for r in data if r["period"] != "all"]
    teal, ochre, ink = "#1A625B", "#AD512C", "#193037"
    fig, (mean_ax, count_ax) = plt.subplots(1, 2, figsize=(10.0, 4.9), sharey=True,
                                            gridspec_kw={"width_ratios": [1.0, 1.05]})
    fig.subplots_adjust(left=0.095, right=0.975, top=0.69, bottom=0.22, wspace=0.16)
    fig.text(0.035, 0.91, f"The final model beat the fixed tree in {overall['wins']} of {overall['weeks']} weeks",
             fontsize=19, weight="bold", color=ink)
    fig.text(0.036, 0.828, "Xinchen Geng’s trailing-tree model compared with his fixed all-feature tree",
             fontsize=12, color="#394D53")
    mean_ax.set_title("Mean weekly CORR difference", loc="left", fontsize=12, weight="bold", color=ink, pad=14)
    count_ax.set_title("Weeks with higher or lower CORR", loc="left", fontsize=12, weight="bold", color=ink, pad=14)
    y = np.arange(len(annual))
    differences = [r["mean_delta"] for r in annual]
    mean_ax.barh(y, differences, height=0.42, color=teal)
    for i, value in enumerate(differences):
        mean_ax.annotate(f"{value:+.4f}", (value, i), xytext=(4, 0), textcoords="offset points",
                         va="center", fontsize=10, color=ink)
    mean_ax.set_xlim(0, 0.0146)
    mean_ax.set_xticks([0, 0.005, 0.01], ["0", "0.005", "0.010"])
    mean_ax.set_yticks(y, [r["period"] + ("*" if r["period"] == "2026" else "") for r in annual])
    mean_ax.set_ylim(len(annual) - 0.45, -0.55)
    mean_ax.set_axisbelow(True)
    mean_ax.grid(axis="x", color="#DBE4E5", linewidth=0.8)
    for i, row in enumerate(annual):
        count_ax.barh(i, row["wins"], height=0.48, color=teal)
        count_ax.barh(i, row["losses"], left=row["wins"], height=0.48, color=ochre)
        for x, label in ((row["wins"]/2, f"{row['wins']} higher"),
                         (row["wins"] + row["losses"]/2, f"{row['losses']} lower")):
            count_ax.text(x, i, label, ha="center", va="center", color="white", weight="bold", fontsize=8.6)
    count_ax.set_xlim(0, 54)
    count_ax.set_xticks([0, 13, 26, 39, 52])
    for ax in (mean_ax, count_ax):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=10, colors="#3C5058")
    year, month, day = overall["worst_date"].split("-")
    worst_date = f"{int(day)} {date(int(year), int(month), int(day)).strftime('%b')} {year}"
    fig.text(0.035, 0.075,
             f"* Through 31 July 2026. The largest weekly shortfall was {abs(overall['worst_delta']):.4f} CORR on {worst_date}."
             .replace("-", "−"), fontsize=10.5, color="#3C5058")
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, help="Optional local clone of the pinned public repository")
    parser.add_argument("--output", type=Path, default=PACKAGE)
    args = parser.parse_args()
    evidence, figures = args.output / "evidence", args.output / "figures"
    for target in (evidence, figures):
        target.mkdir(parents=True, exist_ok=True)
    full, sources = weekly_scores(args.repo)
    primary = [r for r in full if r["date"] <= "2026-07-31"]
    if len(primary) != 187:
        raise ValueError("Primary analysis requires 187 Fridays.")
    models, comparisons = summarize(primary)
    receipt = {
        "owner": "Xinchen Geng", "repo": REPO, "commit": COMMIT, "sources": sources,
        "primary": {"weeks": len(primary), "first": primary[0]["date"], "last": primary[-1]["date"],
                    "stock_date_rows": sum(r["stock_count"] for r in primary),
                    "reason_for_cutoff": "Preserves the previously specified 187-week comparison window."},
        "full_archive": {"weeks": len(full), "first": full[0]["date"], "last": full[-1]["date"],
                         "additional_dates": [r["date"] for r in full[len(primary):]],
                         "equal_week_means": {model: {metric.upper(): fmean(r[f"{model}_{metric}"] for r in full)
                                                      for metric in METRICS} for model in MODELS}},
        "method": "Source CORR and NCORR are cross-sectional within a date. Raw CORR is primary and "
                  "neutralized CORR supplemental. Each week receives equal weight. Weekly counts match "
                  "across both sources. Aggregate CSVs alone cannot verify ticker identity.",
        "interpretation": "These models used previously examined development history. Chronological evaluation "
                          "and descriptive uncertainty intervals do not remove model-selection bias.",
        "uncertainty": {"method": "Circular blocks of paired weekly differences sampled with replacement "
                                  "and trimmed to 187 values. Percentile bounds for the pooled mean only.",
                        "block_weeks": [13, 26], "replicates": REPLICATES, "seed": SEED},
    }
    write_csv(evidence / "shared_weekly_corr.csv", primary)
    write_csv(evidence / "annual_and_overall_corr.csv", models)
    write_csv(evidence / "paired_corr_differences.csv", comparisons)
    (evidence / "weekly_sources.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    historical_figure(figures / "historical_comparison.png", comparisons)


if __name__ == "__main__":
    main()
