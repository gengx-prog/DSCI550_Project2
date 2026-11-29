"""Replay both published B0s and change only the feature-subsampling seed in each direction.

Requires pandas, numpy, scipy, pyarrow, LightGBM and its scikit-learn interface
(tested with scikit-learn 1.8.0). Supply the archived Nov 5 v6.0 features.json,
train.parquet and validation.parquet in one directory via --raw. The large raw
files are external inputs. The optional --processed and --xinchen-model flags
add independent checks against the local historical handoff. Public references are
downloaded at immutable Git commits. No Numerai account or live submission is used.
"""
import argparse
import hashlib
import io
import json
import re
import tempfile
import urllib.request
from importlib.metadata import version
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.special import ndtri
from scipy.stats import rankdata


TEAM = "https://raw.githubusercontent.com/snadig-usc/DSCI550_Project2/f2485abebe1faca460c47555f2f6be1d0485dc5e/"
FORK = "https://raw.githubusercontent.com/gengx-prog/DSCI550_Project2/22a0b43b19bb3e403234c3e2d533a2a4aee29037/XinchenGeng_1106baseline/"
RESULT = "results/xinchen_baseline_20261105_latest/"
KEYS = ["numerai_ticker", "date"]
TARGETS = ["target", "target_jupiter_60"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ordered_sample(raw, processed, features, evidence):
    columns = KEYS + TARGETS + features
    table = pq.read_table(raw / "train.parquet", columns=columns)
    raw_rows = len(table)
    table = table.filter(pc.is_valid(table["target"]))
    assert table["target"].equals(table["target_jupiter_60"])
    positions = pd.RangeIndex(len(table)).to_series().sample(n=200_000, random_state=7).to_numpy()
    sample = table.take(positions).to_pandas()
    sample["date"] = pd.to_datetime(sample["date"])
    evidence.update(raw_training_rows=raw_rows, eligible_training_rows=len(table), sample_rows=len(sample),
                    training_target_aliases_equal_on_all_eligible_rows=True)
    if processed:
        archived = pq.read_table(processed / "train.parquet", columns=KEYS + [TARGETS[1]] + features)
        assert len(archived) == len(table)
        check = archived.take(positions).to_pandas()
        pd.testing.assert_frame_equal(sample[check.columns], check, check_dtype=False)
        evidence["raw_and_prepared_sample_keys_features_labels_match_in_order"] = True
    # The original Windows run used pandas' default CRLF. Pin it across platforms.
    text = sample[KEYS].to_csv(index=False, date_format="%Y-%m-%d", lineterminator="\r\n")
    evidence["ordered_training_key_sha256_crlf"] = digest(text.encode())
    evidence["sample_feature_bytes_sha256"] = digest(sample[features].to_numpy(dtype=np.int8).tobytes())
    return sample


def evaluation_frame(raw, processed, features, evidence):
    filters = [("data_type", "=", "validation"), ("date", ">=", "2023-01-06"), ("date", "<=", "2026-07-31")]
    data = pq.read_table(raw / "validation.parquet", columns=KEYS + TARGETS + features, filters=filters)
    data = data.filter(pc.is_valid(data["target"]))
    assert data["target"].equals(data["target_jupiter_60"])
    frame = data.to_pandas()
    frame["date"] = pd.to_datetime(frame["date"])
    assert not frame.duplicated(KEYS).any()
    if processed:
        archived = pd.read_parquet(processed / "holdout.parquet", columns=KEYS + [TARGETS[1]] + features)
        pd.testing.assert_frame_equal(frame[archived.columns], archived, check_dtype=False)
        evidence["raw_and_prepared_evaluation_keys_features_labels_match_in_order"] = True
    evidence.update(weeks=int(frame.date.nunique()), stock_date_rows=len(frame),
                    first_week=str(frame.date.min().date()), last_week=str(frame.date.max().date()),
                    evaluation_target_aliases_equal_on_all_rows=True)
    return frame


def weekly_corr(pred, y):
    # Preserve float32 target centering/power as in the original scoring functions.
    p = ndtri((rankdata(pred, method="average") - .5) / len(pred))
    t = y - y.mean()
    return float(np.corrcoef(np.sign(p) * abs(p) ** 1.5, np.sign(t) * abs(t) ** 1.5)[0, 1])


def forest_hash(model):
    # Canonical tree dump excludes formatting and runtime metadata in the model footer.
    trees = model.dump_model()["tree_info"]
    return digest(json.dumps(trees, sort_keys=True, separators=(",", ":")).encode())


def main():
    if not __debug__:
        raise RuntimeError("Run without -O or -OO so every validation assertion executes.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--processed", type=Path)
    parser.add_argument("--xinchen-model", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "evidence")
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "dsci550-b0-sources")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    sources = {}

    def reference(url):
        path = args.cache / digest(url.encode())
        if not path.exists():
            with urllib.request.urlopen(url, timeout=90) as response:
                path.write_bytes(response.read())
        data = path.read_bytes()
        sources[url] = digest(data)
        return data

    for base, names in [(TEAM, ["code/common.py", "code/03_prepare.py", "code/04_experiments.py"]),
                        (FORK, ["scripts/run_xinchen_baseline.py", "scripts/run_experiments.py"])]:
        for name in names:
            reference(base + name)
    record = json.loads(reference(FORK + RESULT + "run.json"))
    team_scores = pd.read_csv(io.BytesIO(reference(TEAM + "results/model/holdout_per_date.csv")), parse_dates=["date"]).set_index("date")
    xin_scores = pd.read_csv(io.BytesIO(reference(FORK + RESULT + "per_date_metrics.csv")), parse_dates=["date"])
    xin_scores = xin_scores.loc[xin_scores.split == "holdout"].set_index("date")
    assert team_scores.index.equals(xin_scores.index)
    metadata = (args.raw / "features.json").read_bytes()
    features = [f for f in json.loads(metadata)["feature_sets"]["small"] if f != "feature_country"]
    assert features == record["features"]
    evidence = {"feature_count": len(features), "features_json_sha256": digest(metadata)}
    sample = ordered_sample(args.raw, args.processed, features, evidence)
    assert evidence["ordered_training_key_sha256_crlf"] == record["train_sample_keys_sha256"]
    frame = evaluation_frame(args.raw, args.processed, features, evidence)
    groups = frame.groupby("date", sort=True).indices
    weeks = pd.DatetimeIndex(groups, name="date")
    assert weeks.equals(team_scores.index)
    assert np.array_equal([len(v) for v in groups.values()], xin_scores.n_rows)
    team_bytes = reference(TEAM + "results/model/models/B0_0.txt")
    team_text = team_bytes.decode()
    stored = dict(re.findall(r"^\[([a-z_]+): ([^\]]+)\]$", team_text, re.MULTILINE))
    team_seed = int(stored["feature_fraction_seed"])
    team_params = {k: record["params"][k] for k in (
        "n_estimators", "learning_rate", "max_depth", "num_leaves", "colsample_bytree", "verbosity", "random_state")}
    team_params["n_jobs"] = int(stored["num_threads"])
    xin_params = record["params"]
    fits = {
        "team_refit": team_params,
        "xinchen_refit": xin_params,
        "team_with_xinchen_feature_seed": {**team_params, "feature_fraction_seed": xin_params["feature_fraction_seed"]},
        "xinchen_with_team_feature_seed": {**xin_params, "feature_fraction_seed": team_seed},
    }
    models = {"team_released": lgb.Booster(model_str=team_text)}
    if args.xinchen_model:
        assert digest(args.xinchen_model.read_bytes()) == record["model_sha256"]
        models["xinchen_archived"] = lgb.Booster(model_file=str(args.xinchen_model))
    for name, params in fits.items():
        print("Fitting", name, flush=True)
        models[name] = lgb.LGBMRegressor(**params).fit(sample[features], sample["target"]).booster_

    scores = pd.DataFrame({"team_published_corr": team_scores.B0, "xinchen_published_corr": xin_scores.CORR})
    scores["stock_date_rows"] = xin_scores.n_rows
    matrix = frame[features]
    labels = frame["target"].to_numpy()
    hashes, preds = {}, {}
    for name, model in models.items():
        print("Scoring", name, flush=True)
        hashes[name] = forest_hash(model)
        preds[name] = model.predict(matrix, num_threads=team_params["n_jobs"])
        scores[name] = [weekly_corr(preds[name][ids], labels[ids]) for ids in groups.values()]

    matches = {}
    for name, expected in [
        ("team_released", "team_published_corr"), ("team_refit", "team_published_corr"),
        ("xinchen_refit", "xinchen_published_corr"), ("team_with_xinchen_feature_seed", "xinchen_published_corr"),
        ("xinchen_with_team_feature_seed", "team_published_corr")]:
        matches[name] = {"reference": expected, "max_abs_weekly_corr_error": float((scores[name] - scores[expected]).abs().max())}
    if args.xinchen_model:
        matches["xinchen_archived"] = {"reference": "xinchen_published_corr", "max_abs_weekly_corr_error":
                                        float((scores.xinchen_archived - scores.xinchen_published_corr).abs().max())}
    pair_checks = {}
    for name, other in [("team_refit", "team_released"), ("xinchen_refit", "xinchen_archived"),
                        ("team_with_xinchen_feature_seed", "xinchen_refit"),
                        ("xinchen_with_team_feature_seed", "team_released")]:
        if other in preds:
            pair_checks[f"{name}_vs_{other}"] = {
                "max_absolute_prediction_difference": float(np.max(np.abs(preds[name] - preds[other]))),
                "equal_tree_dump": hashes[name] == hashes[other],
                "exactly_equal_predictions": int(np.count_nonzero(preds[name] == preds[other]))}
    assert max(v["max_abs_weekly_corr_error"] for v in matches.values()) < 1e-6, matches
    assert all(v["max_absolute_prediction_difference"] < 1e-10 for v in pair_checks.values()), pair_checks
    result = {
        "status": "passed", "scope": "Original fixed B0s only, on 187 matched historical holdout dates.",
        "conclusion": "Changing just the feature_fraction_seed reproduced the other B0 in both directions.",
        "input_checks": evidence, "source_sha256": sources, "archived_xinchen_model_sha256": record["model_sha256"],
        "package_versions": {k: version(k) for k in ("lightgbm", "pandas", "pyarrow", "numpy", "scipy")},
        "team_original_package_versions": "Unpinned; check against the released model and per-week scores.",
        "team_saved_parameters": {k: stored[k] for k in ("seed", "num_threads", "feature_fraction", "feature_fraction_seed",
                                  "bagging_seed", "data_random_seed", "deterministic", "force_col_wise", "force_row_wise")},
        "xinchen_original_packages": record["packages"], "refit_parameters": fits,
        "mean_weekly_corr": scores.drop(columns="stock_date_rows").mean().to_dict(),
        "xinchen_minus_team_published_mean_corr": float((xin_scores.CORR - team_scores.B0).mean()),
        "weekly_score_checks": matches, "prediction_checks": pair_checks, "canonical_tree_sha256": hashes,
    }
    scores.to_csv(args.output / "b0_reconciliation_weekly.csv", index_label="date", date_format="%Y-%m-%d")
    (args.output / "b0_reconciliation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"means": result["mean_weekly_corr"], "checks": pair_checks}, indent=2))


if __name__ == "__main__":
    main()
