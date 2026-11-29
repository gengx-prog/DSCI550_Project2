# Xinchen Geng’s baseline and validation contribution

DSCI 550 Project 2 · Numerai Classic v6 · November 28, 2026

The [manuscript section](Xinchen_Baseline_Validation.docx) and [editable presentation slide with speaker notes](Xinchen_Baseline_Validation.pptx) are ready to insert in the team deliverables. The [historical figure](figures/historical_comparison.png) and [weekly evidence](evidence/shared_weekly_corr.csv) cover Xinchen’s original small B0, fixed all-feature LightGBM, and final ensemble. The team’s public B0 serves as an independent reference in the seed check.

## Historical findings

The 187 Fridays from January 6, 2023 through July 31, 2026 contain 1,261,556 stock-date observations. Each date receives equal weight. The original B0 sampled 200,000 rows, used 100 numeric features, and fit 300 LightGBM trees. Its fixed training period ended in December 2018. The chronological partitions used a 65-business-day gap for a 60-business-day target. The final ensemble combines a multitarget ensemble with a tree trained on four recent years of eligible data.

| Xinchen model | Mean CORR | CORR SD | Mean NCORR |
|---|---:|---:|---:|
| Small B0 | 0.00950 | 0.01177 | 0.01009 |
| Fixed all-feature LightGBM | 0.02649 | 0.01699 | 0.03079 |
| Final ensemble, trailing_tree_25 | 0.03350 | 0.01903 | 0.03936 |

The final ensemble led the fixed baseline in 136 weeks and trailed it in 51. The mean paired CORR gain was 0.00701. A circular bootstrap using 13-week blocks gave a 95% interval from 0.00351 to 0.01056. Model development had already used this period, so the interval describes these historical comparisons conditional on the selected models. In the second quarter of 2026 the final ensemble trailed the fixed model by 0.00382 on average. The longer 189-week comparison in Xinchen’s [published report](https://github.com/gengx-prog/DSCI550_Project2/blob/22a0b43b19bb3e403234c3e2d533a2a4aee29037/reports/PROJECT2_EXPERIMENT_REPORT.md) additionally includes August 7 and 14.

## B0 reconciliation

Both pipelines drew the same 200,000 training records in the same order. The 100 feature columns, primary targets and evaluation data matched. Both set the top-level seed to 7. The independent reference resolved the LightGBM feature-sampling seed to 7040. Xinchen explicitly set it to 7. Swapping just that setting in both directions reproduced the other baseline up to a maximum absolute prediction error of 2.23e-16. Xinchen’s original configuration reproduced every archived prediction exactly. His mean CORR was 0.00949644 and the reference mean was 0.00376854. [Replay evidence](evidence/b0_reconciliation.json) · [Weekly replay](evidence/b0_reconciliation_weekly.csv)

## Runtime and prospective evidence

On a single 7,030-stock round, median inference times were 0.042 s for B0, 0.130 s for the fixed baseline and 0.968 s for the final ensemble. The measurement includes loading weights, prediction and ranking, with one warm-up and three timed CPU trials. Full-ensemble training time was not recorded. Both files submitted in round 1409 matched the local rerun exactly and Numerai accepted all 7,030 tickers in both slots. At the November 28 check both slots had pending scores. Small B0 was timed offline. [Runtime and hardware definitions](evidence/runtime.csv) · [Round 1409 receipts](evidence/round1409_receipts.json)

## Reproduction

Run the commands below from the extracted contribution directory. Each output path under `replay` is separate from the archived evidence.

**Offline verification.** Python 3.10 or later can recompute the weekly summaries, paired wins, and seed-swap checks and verify the delivered file hashes. It needs no additional packages. This checks the recorded round 1409 counts as of the report date.

```powershell
python scripts/verify_handoff.py
```

**Weekly analyses and figure.** The analysis used Python 3.13.7. Install the listed packages in a virtual environment. Two public CSVs at the pinned commit supply all three model series. The script checks their hashes before rebuilding the outputs. Passing `--repo PATH` uses a local Git clone with that commit, including when working offline.

```powershell
python -m pip install -r requirements.txt
python scripts/compare_weekly.py --output replay/weekly
```

**Full baseline refit.** Supply a v6.0 raw directory containing `features.json`, `train.parquet` and `validation.parquet`. The original November 5 snapshot occupies about 3.6 GB. Input row counts, the ordered training-sample hash, the two public score series and the released reference model constrain the replay. The script fetches its small public references at pinned commits. Optional prepared Parquet files and the archived B0 checkpoint enable additional exact comparisons. [Original snapshot manifest](https://github.com/gengx-prog/DSCI550_Project2/blob/22a0b43b19bb3e403234c3e2d533a2a4aee29037/XinchenGeng_1106baseline/results/xinchen_baseline_20261105_latest/data_provenance/manifest.json)

```powershell
$project = 'G:/DSCI-550/Project2'
$snapshot = "$project/snapshots/xinchen_20261105_latest"
python scripts/reconcile_b0.py --raw "$snapshot/data/raw/v6.0" --processed "$snapshot/data/processed/v6.0" --xinchen-model "$project/results/xinchen_baseline_20261105_latest/models/B0_small_main.txt" --output replay/b0
```

With just the raw directory, use `python scripts/reconcile_b0.py --raw PATH_TO_V6 --output replay/b0`. A second full refit on the November 16 round-1399 raw snapshot gave exactly the same 187 weekly scores for both models and both seed swaps. Current download URLs can serve a newer snapshot. These two archived snapshots were tested end to end. [Alternate snapshot check](evidence/b0_alternate_snapshot.json)

**Recheck live receipts and runtime.** These two commands use Xinchen’s full Project2 workspace, including the frozen weights, project inference modules, round-specific live input and archived submission files. Use the project’s original environment for this step. The small handoff contains the verified evidence. The receipt command reads Numerai’s public API, so later score counts may differ from the November 28 snapshot. Neither command submits predictions.

```powershell
New-Item -ItemType Directory -Force replay | Out-Null
python scripts/check_round1409.py --project "$project" --output replay/receipts.json
$cpuName = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
python scripts/benchmark_runtime.py --project "$project" --cpu-name "$cpuName" --output replay/runtime.csv
```

[Annual and overall metrics](evidence/annual_and_overall_corr.csv) · [Paired differences and block intervals](evidence/paired_corr_differences.csv) · [Pinned sources, coverage and scoring definitions](evidence/weekly_sources.json)
