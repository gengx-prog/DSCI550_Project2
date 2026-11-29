"""Time three Xinchen models on one complete, round-pinned live universe, without uploading."""
import argparse
import csv
import json
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

import lightgbm
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def benchmark(project, destination, cpu_name):
    sys.path.insert(0, str(project / "scripts"))
    import generate_frozen_pair as pair

    threads = 4
    process = psutil.Process()
    allowed = process.cpu_affinity()
    if len(allowed) < threads:
        raise RuntimeError("This benchmark requires four available logical CPUs.")
    process.cpu_affinity(allowed[:threads])
    frame, _, _ = pair.read_live(1409, project / "data/live/v6.0/round1409")
    archive = project / "output/paired_frozen_round1409"
    generation = read(archive / "manifest.json")
    for model_file, expected in generation["model_sha256"].items():
        pair.verify_hash(project / model_file, expected)
    small = project / "results/xinchen_baseline_20261116_round1399_latest"
    small_run = read(small / "run.json")
    small_weights = small / "models/B0_small_main.txt"
    pair.verify_hash(small_weights, small_run["model_sha256"])
    fixed = project / "results/fixed_baseline_20261122_round1404"
    fixed_run = read(fixed / "run.json")
    fixed_plan = read(fixed / "protocol.json")
    network = project / "results/multitarget_20261120"
    network_run = read(network / "run.json")
    network_fit = read(network / "training.json")

    def single_tree(weights):
        return pair.checked_submission(frame, pair.predict_frame(weights, frame, threads))

    def final_ensemble():
        day = frame[pair.KEYS].copy()
        day[pair.BAG] = pair.predict_bag(pair.PRIOR / pair.BAG, frame, threads)
        annual = pair.ORIGINAL / "tree_blend/annual_live/model.txt"
        day[pair.ANNUAL] = pair.predict_frame(annual, frame, threads)
        blended = pair.rank_ensemble(day, [pair.BAG, pair.ANNUAL])
        day[pair.BASE] = pair.checked_submission(frame, blended)["prediction"].to_numpy()
        day["net"] = pair.predict_multitarget(pair.NETWORK, frame, threads)
        net25 = pair.predict_blends(day, [pair.REFERENCE])[pair.REFERENCE]
        day[pair.REFERENCE] = pair.checked_submission(frame, net25)["prediction"].to_numpy()
        day["recent"] = pair.predict_frame(pair.DEST / "live_1404/model.txt", frame, threads)
        final = pair.forecasts(day, [pair.REFERENCE, pair.MODEL])[pair.MODEL]
        return pair.checked_submission(frame, final)

    cases = [
        ("xinchen_B0_small_corr", lambda: single_tree(small_weights), None,
         small_run["training"]["training_seconds"], small_run["elapsed_seconds"],
         "One LightGBM fit on 200,000 sampled rows and 100 features. The full offline run also reads data, scores tuning and historical holdout and produces artifacts.",
         f"LightGBM CPU, {small_run['params']['n_jobs']} threads. Historical CPU model unrecorded.",
         "results/xinchen_baseline_20261116_round1399_latest/run.json"),
        ("xinchen_fixed_all_features_corr", lambda: single_tree(fixed / "model.txt"), "JACKIE_GENG_BASELINE",
         fixed_run["training_seconds"], fixed_run["elapsed_seconds"],
         "One LightGBM dataset construction and 800-tree fit on 1.2 million sampled rows with 1,039 features. The full offline run also samples inputs and generates historical predictions.",
         f"LightGBM CPU, {fixed_plan['params']['num_threads']} threads. Historical CPU model unrecorded.",
         "results/fixed_baseline_20261122_round1404/run.json | results/fixed_baseline_20261122_round1404/protocol.json"),
        ("xinchen_trailing_tree_25_corr", final_ensemble, "JACKIE_GENG", None, None,
         f"Aggregate training and end-to-end offline elapsed times were not recorded for this composite. The four-target network component's training and historical-prediction run took {network_run['elapsed_seconds']:.3f} seconds. It is only one component.",
         f"Tree components use LightGBM CPU. Network component training used {network_fit['gpu_name']} with PyTorch {network_fit['torch_version']}.",
         "results/multitarget_20261120/run.json | results/multitarget_20261120/training.json | results/trailing_four_year_20261122/plan.json | output/paired_frozen_round1409/manifest.json"),
    ]
    expected = {
        slot: pd.read_csv(archive / record["filename"], float_precision="round_trip")
        for slot, record in generation["files"].items()
    }
    samples = {case[0]: [] for case in cases}
    with threadpool_limits(limits=threads):
        # Warm each model once, then cycle through the same three models for each timed trial.
        for trial in range(4):
            for model, predict, slot, *_ in cases:
                start = perf_counter()
                output = predict()
                seconds = perf_counter() - start
                if slot is not None:
                    pd.testing.assert_frame_equal(output, expected[slot], check_exact=True)
                if len(output) != len(frame) or not output.numerai_ticker.is_unique:
                    raise ValueError("Inference did not return one row per stock.")
                if trial:
                    samples[model].append(seconds)

    rows = []
    for model, _, slot, fit_time, run_time, description, fit_device, sources in cases:
        times = samples[model]
        rows.append(dict(
            series=model, archived_fit_seconds=fit_time, archived_offline_run_seconds=run_time,
            archived_timing_scope=description, archived_training_hardware=fit_device,
            inference_round=1409, feature_date=generation["feature_date"], stocks=len(frame),
            measured_inference_seconds_median=round(statistics.median(times), 6),
            measured_inference_seconds_trials=" | ".join(f"{value:.6f}" for value in times),
            measured_inference_hardware=f"{cpu_name}; CPU only; {threads} logical CPUs; {threads} threads",
            measured_software=f"Python {platform.python_version()}, LightGBM {lightgbm.__version__}, pandas {pd.__version__}",
            measured_inference_scope="One untimed warm-up, three timed trials. Starts with the full live frame in memory, loads weights per trial, predicts and ranks all stocks. Excludes importing libraries, reading live parquet, CSV writing, uploads and training.",
            prediction_check="Exactly matched the two-column round-1409 submission file." if slot else "Historical B0 checkpoint applied offline to this live universe; no submission receipt for this model in this round.",
            archived_sources=sources,
        ))
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cpu-name", required=True, help="CPU name reported by the benchmark host.")
    args = parser.parse_args()
    benchmark(args.project.resolve(), args.output, args.cpu_name)
