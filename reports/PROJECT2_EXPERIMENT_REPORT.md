# Ranking stocks in Numerai Classic v6

**DSCI 550 · Project 2 experiment report · November 28, 2026**<br>
Historical evaluation through August 14, 2026. Competition records through round 1408, checked November 28 at 04:43 Pacific.

## Abstract

Can a model that learns from more stocks, more features, and more recent outcomes improve on a fixed LightGBM model when ranking stocks within a week? On 189 matched historical weeks, the final ensemble increased average neutralized correlation (NCORR) from **0.030727 to 0.039274**, an absolute gain of **0.008547**, or **27.8%**. It outscored the fixed model in 152 weeks and in all four calendar-year groups. The final recipe combined a multitarget ensemble with a LightGBM model trained on four years of eligible observations. A controlled sample-size experiment, a rejected CatBoost addition, and a quarter in which the final model trailed the baseline show where adding complexity failed to help.

The development period influenced model selection. The strongest independent test available at the reporting date was the first live scoring day for the final release. In round 1404 its NCORR was **−0.022605**, below the baseline’s **−0.005654**. Its contribution to Numerai’s Meta Model was also lower. Both submissions to round 1408 were accepted and awaited scoring. All the recorded live scores were provisional. [Weekly historical scores](evidence/weekly_comparison.csv) · [Official round observations](evidence/live_rounds.csv)

## 1. Prediction task and comparison

Numerai Classic asks participants to rank the stocks in each released universe using anonymized features. Each forecast assigns one number between zero and one to each ticker. In this study, a larger number expresses a higher predicted position against the other stocks on that date. The target is Numerai’s 60-day Jupiter target, `target_jupiter_60`. The anonymized inputs, changing stock universe and delay before outcomes mature make it possible to test a model on genuinely future forecasts. They also limit the economic explanations that can be inferred from an individual feature. [Numerai data documentation](https://docs.numer.ai/numerai-tournament/data) · [Submission protocol](https://docs.numer.ai/numerai-tournament/submissions)

Two baselines answer different questions. **B0**, the original course baseline, used 100 small-set features and 200,000 sampled training rows. It measures progress from the first working pipeline. The **fixed all-feature baseline** used 1,039 numeric features, 1.2 million sampled rows and one 800-tree LightGBM. It occupied the dedicated live slot `JACKIE_GENG_BASELINE`. This stronger reference is the denominator for the headline result. The evolving main slot, `JACKIE_GENG`, held different models in different rounds, so every live comparison below identifies its release. [Baseline archive](../XinchenGeng_1116baseline/README.md) · [Submission archive](../numerai_submissions/README.md)

Three questions shaped the experiments. First, could more features or a larger sample improve a single model under otherwise matched conditions? Second, did a model trained on recent eligible history add information to a diversified ensemble? Third, did the historical advantage survive when both slots forecast the same live universe before its outcomes were known?

## 2. Data, timing and scoring

The unit of observation was a stock on a feature date, keyed by `numerai_ticker` and `date`. The fixed training file contained **4,329,443 stock-date rows across 835 weeks** from January 2003 to December 2018. The original pipeline checked for duplicate keys within files and overlapping keys across training and validation. It retained rows with the appropriate data type and a mature primary target. The November snapshot’s validation file included 85,497 test-type rows and 166,834 rows in the fixed split’s embargo periods. Neither group entered the fixed historical comparison. The text field `feature_country` was excluded from numeric models. [Cleaning and partition record](../XinchenGeng_1116baseline/results/xinchen_baseline_20261116_round1399_latest/data_provenance/cleaning_report.json) · [Split manifest](../XinchenGeng_1116baseline/results/xinchen_baseline_20261116_round1399_latest/data_provenance/split_manifest.json)

| Role in the final historical comparison | First and last observed dates | Weeks | Stock-date rows |
|---|---|---:|---:|
| Original fixed training pool | Jan 3, 2003 – Dec 28, 2018 | 835 | 4,329,443 |
| Selection and forward validation (CV) | Apr 5, 2019 – Sep 30, 2022 | 183 | 1,211,007 |
| Reused development history | Jan 6, 2023 – Aug 14, 2026 | 189 | 1,275,804 |

The first pilot used a fixed training file. In the subsequent walk-forward experiments, each annual model used the historical observations available before that evaluation year. The latest allowable training date was strictly earlier than the first evaluation date minus 65 weekdays. The cutoff was applied before sampling. This gap accommodated the delayed 60-day label. A prior evaluation year could supply training labels to a later fold once those outcomes matured. Randomly splitting stock rows would have put stocks from the same week on both sides of the split and would have obscured this timing constraint.

**CORR** measures the association between a model’s stock rankings and the target using Numerai’s correlation function. **NCORR**, the primary historical metric, first removes the specified risk exposures from the prediction. Both were calculated on each complete stock cross-section and averaged with equal weight per week. The 189 development weeks ranged from 6,458 to 7,208 stocks each. A week with more stocks therefore did not receive more weight in the final mean. Positive-week counts, paired wins, week-to-week standard deviations and drawdowns of the cumulative score describe different aspects of performance. A score drawdown is the decline from an earlier peak in the cumulative sum of weekly correlations, measured in correlation-score units. [Weekly observations](evidence/weekly_comparison.csv) · [Scoring definitions](https://docs.numer.ai/numerai-tournament/scoring)

The competition also scores **NMMC**, the contribution of a neutralized prediction to Numerai’s live Meta Model. Classic v6 assigns weights of 8 to NCORR and 32 to NMMC in the configured score combination. Historical experiments could compute a contribution against the public `lgbm_jupiter_60` benchmark. Only the platform could supply the corresponding live NMMC here. The reported percentage gains use the baseline correlation score as their denominator. [Numerai scoring and payout metrics](https://docs.numer.ai/numerai-tournament/scoring)

## 3. What the early experiments established

The pilot changed one aspect of the small model at a time. Increasing the feature set from 100 to 350 while keeping the 200,000-row sample and tree settings fixed raised mean NCORR from 0.013674 to 0.018829 in selection and from 0.010118 to 0.012638 in the original 186-week holdout. A model trained on a 20-day auxiliary target scored 0.011770 on that holdout, and its rank blend with B0 scored 0.012244. The larger feature set won the prespecified selection comparison. Once that holdout had been examined it became development evidence for later designs. [Candidate-level results](evidence/experiment_summary.csv)

The next experiment gave eight candidates the same annual refitting protocol. At 350 features, increasing the LightGBM sample from 200,000 to 600,000 rows improved development NCORR from 0.017685 to 0.023241. Combining three seeds on the same 600,000-row sample raised it to 0.026444. A recency- and date-weighted version reached 0.021038. This weighting experiment changed two things together: it favored more recent dates and equalized weight across sampled dates. Its result applies to the combined rule. A three-family LightGBM, XGBoost and CatBoost ensemble achieved the highest development mean (0.027207), while the prespecified CV rule chose the three-seed LightGBM. That choice preserved a usable test of the selection rule. [Candidate-level results](evidence/experiment_summary.csv)

The pilot and the eight-model comparison ended on July 24, 2026. Subsequent runs gained three additional mature dates, taking the common development sample to 189 weeks. For example, the three-seed 600,000-row ensemble scored 0.026444 on 186 weeks and 0.026297 on 189. Differences between such figures include the change of dates. In the remainder of the report the central model comparisons use the same 189 weeks. [Experiment windows and row counts](evidence/experiment_summary.csv)

The round-1399 study provides a second sample-size check. With 350 features, the same three seeds and the same tree settings, expanding each member from 600,000 to 1.2 million rows **reduced** development NCORR from 0.026297 to 0.023649. O3 kept the larger sample but changed the tree count, learning rate, subsampling and regularization together. Its selection mean rose to 0.033555 and its development mean to 0.027082. Against the 600,000-row ensemble, that development gain was 0.000785. O3’s maximum cumulative NCORR drawdown increased from 0.057755 to 0.069851 and the paired interval for the mean difference included zero. The stronger result in the earlier sample-size experiment did not generalize to a second doubling. [Round-1399 experiment and paired comparisons](../optimized_model_round1399/results/model_optimization_20261116_round1399/OPTIMIZATION_REPORT_ZH.md)

## 4. Building the submitted ensemble

| Model on the matched 189-week comparison | Selection NCORR | Development CORR | Development NCORR |
|---|---:|---:|---:|
| Original 100-feature B0 | 0.013674 | 0.009576 | 0.010132 |
| Round 1399 · regularized three-seed model (O3) | 0.033555 | 0.023547 | 0.027082 |
| Fixed all-feature baseline | 0.036616 | 0.026486 | 0.030727 |
| Four LightGBMs covering the full fixed training pool | 0.040405 | 0.030354 | 0.034466 |
| Annually refitted all-feature LightGBM | 0.037821 | 0.029889 | 0.034519 |
| Round 1401 · equal blend of the preceding two approaches | 0.040942 | 0.031491 | 0.036371 |
| Round 1403 · 25% multitarget network (net25) | 0.041946 | 0.031088 | 0.036681 |
| **Round 1404 · 25% four-year LightGBM** | **0.042887** | **0.033487** | **0.039274** |

Selection values use 183 weeks. The development columns use identical weekly populations. Each row describes a complete training and prediction recipe; individual changes can be isolated only in the matched experiments described below. [Full experiment matrix](evidence/experiment_summary.csv)

**Feature and training coverage.** Moving from B0 to the fixed all-feature model changed the number of features, the sample size and the tree settings. A separate ridge regression held the sample, weights and regularization fixed while expanding just the feature set from 350 to 1,039 columns. Its mean development NCORR increased by 0.006323. For trees, partitioning the full fixed training pool into four disjoint subsets and averaging the four fitted members’ stock ranks raised mean NCORR from 0.030727 to 0.034466. That comparison tested broader training coverage and ensembling together. [Feature and tree comparisons](evidence/experiment_summary.csv)

**Updating the training window.** A separate all-feature tree sampled up to 1.2 million mature rows available at the start of each evaluation year. It reached nearly the same development NCORR as the four fixed members. Combining these two sources of rankings equally produced 0.036371, above either component. Against O3, the resulting round-1401 blend won 156 of 189 development weeks. Its mean NCORR advantage of 0.009288 had a 13-week block interval of [0.004950, 0.013301]. The two training schemes offered different predictions even at similar average performance levels. [Paired comparisons](evidence/paired_intervals.csv)

**Adding target diversity.** The round-1403 search included a deeper tree and a small neural network trained on four 60-day targets: Jupiter, Factor Feature Neutral, Camille and Irina. The chosen blend combined 75% of the round-1401 ranks with 25% of the network ranks. Its NCORR gain over the prior release was small (+0.000311), with a 13-week block interval from −0.000860 to +0.001474. Raw CORR fell by 0.000402 while fixed benchmark contribution rose by 0.000320. Gains in NCORR were concentrated in the first 33 observed weeks of 2026. These results justified keeping the component available for testing, with little evidence for a persistent advantage on its own. [Candidate results](evidence/experiment_summary.csv) · [Paired intervals](evidence/paired_intervals.csv)

**Restricting one component to recent history.** The final release used 75% of net25’s within-date ranks and 25% of the ranks from a new 800-tree LightGBM. The new member trained on at most 750,000 rows from the four years immediately preceding the label-maturity cutoff, using the same 1,039 numeric features. Separately ranking each component before each blend puts their outputs on a common scale. Repeating this at every layer is important when reproducing the final predictions. The final release exceeded net25 by 0.002593 NCORR across 189 weeks, with 130 weekly wins. Fixed benchmark contribution increased from 0.004866 to 0.006794. [Experiment matrix](evidence/experiment_summary.csv) · [Paired comparisons](evidence/paired_intervals.csv)

Two alternatives help interpret this last change. A 25% CatBoost blend reached 0.036110 development NCORR against net25’s 0.036681, and lowered historical benchmark contribution. A ticker-history signal tested with delayed labels added no weight under the selection rule. The four-year member was the candidate that improved NCORR while meeting the benchmark-contribution criterion. The development comparison formed part of that promotion decision. [Candidate-level results, including candidates evaluated only in CV](evidence/experiment_summary.csv)

## 5. Where the final model gained and lost

The fixed baseline and round-1404 recipe were joined on week and stock count before calculating any differences. The final recipe won on **NCORR in 152/189 weeks (80.4%)** and on **CORR in 138/189 (73.0%)**. The median weekly NCORR difference was +0.008244, close to the mean of +0.008547. The gain appears across the distribution of weeks, although a substantial minority favored the fixed model. [Paired weekly observations](evidence/weekly_comparison.csv)

![Annual average NCORR for both models and quarterly differences for the 189 matched development weeks.](figures/weekly-ncorr.png)

*Figure 1. Weekly scores are equally weighted within each period. Quarterly differences are main model minus fixed baseline. The 2026 results end on August 14.*

The weakest year for both models, 2025, showed the largest annual improvement. The fixed baseline averaged 0.017803 NCORR and the main model averaged 0.027404. Over their weakest 13 consecutive weeks, October 3 to December 26, 2025, the corresponding means were just 0.001897 and 0.004274. Even the main model’s largest annual gain coexisted with a period of little ranking signal. In the second quarter of 2026 the fixed baseline led by 0.003433 on average across 13 weeks. The observations establish when the advantage weakened. The anonymized data do not establish a market explanation. [Weekly data for Figure 1](evidence/weekly_comparison.csv)

The weekly NCORR standard deviation rose from 0.017504 with the fixed model to 0.021024 with the main model. Positive weeks increased from 180 to 183, and the maximum peak-to-trough decline in the cumulative score fell from 0.054186 to 0.040106. These measurements answer different questions. A model can have more variation in weekly scores, particularly on the upside, while sustaining a smaller consecutive loss of accumulated score.

To quantify variation in the paired mean, we resampled consecutive blocks of weekly **main-minus-fixed** differences. Each of 2,000 circular-block replicates retained 189 observations, allowing adjacent weeks with overlapping 60-day labels to travel together. For 13-week blocks, the central 95% of resampled means ran from **0.005222 to 0.012048**. With 26-week blocks the interval was **0.005764 to 0.011419**. A different comparison, final versus its immediate predecessor net25, yielded **0.000791 to 0.004450** for 13-week blocks. All three intervals describe the observed history conditional on the recipes chosen. They do not account for iterative model selection or estimate the spread of future live scores. [Intervals with model identities, seeds and block lengths](evidence/paired_intervals.csv)

August 21 offered one additional mature date outside both selection windows. Across 7,101 stocks the fixed model scored **0.026861** NCORR and the final model scored **0.026834**. Raw CORR favored the fixed model, 0.031470 against 0.027768. The final model’s ranks for this date were reconstructed after the labels had been published. This extra observation is a historical sensitivity check. The timestamped tournament submissions below provide the prospective evidence. [August 21 scores](evidence/august21_replay.csv)

## 6. Live competition results through round 1408

The platform had released partial scores for three rounds with submissions in both slots. The table uses raw v1 NCORR and NMMC at the latest published scoring date, November 27. Scoring days refer to progress within a round. The scores change as a 60-day target matures. [Round-by-round public evidence](evidence/live_rounds.csv) · [Official scoring definitions](https://docs.numer.ai/numerai-tournament/scoring)

| Round | Main-model release | Scoring day | Fixed NCORR | Main NCORR | Fixed NMMC | Main NMMC |
|---|---|---:|---:|---:|---:|---:|
| 1401 | Equal-weight tree blend | 4 | −0.020017 | −0.013727 | −0.005609 | +0.001664 |
| 1402 | Same files carried from 1401 | 3 | −0.030188 | −0.028224 | −0.005888 | −0.000402 |
| **1404** | **Final four-year blend** | **1** | **−0.005654** | **−0.022605** | **+0.010002** | **−0.000101** |

Round 1404 is the direct live test of the release in Figure 1. Both files arrived on time and covered all 7,075 tickers. On day one the main model trailed by **0.016951 NCORR** and **0.010102 NMMC** (differences calculated before rounding). The earlier main model led in rounds 1401 and 1402, but those rounds used another release, and round 1402 reused the preceding files. Pooling the three rows into a live win rate for the final recipe would mix versions, reused predictions and different degrees of label maturity. At the snapshot cutoff both model profiles had no resolved project scores, and the public profiles returned no NCORR or NMMC leaderboard rank. [Fixed model profile](https://numer.ai/jackie_geng_baseline) · [Main model profile](https://numer.ai/jackie_geng)

The submission record also contains rounds without a pair of official scores. B0 and then O3 were uploaded to the same main slot in round 1399. The later file was selected and carried into round 1400. Round 1403 had a main-slot submission only. For rounds 1405–1407, both models were subsequently run on each round’s archived live inputs. Those six local files had no competition receipts. In round 1408, each model used the November 26 feature date and the fitted round-1404 weights. Both files were accepted, each covering **7,044/7,044 tickers**, and both were marked **late**. Scoring had yet to begin. The continued submission run was scheduled through December 14; future rounds fall outside the results of this report. [Earlier website receipts](../numerai_submissions/README.md) · [Round and slot ledger through 1408](evidence/live_rounds.csv)

## 7. Conclusions

The strongest historical result came from combining broader coverage of older training data with a component fitted only to recent mature observations. The four-year component raised average NCORR even against an already diversified predecessor. The original B0 makes this progress visible, but the fixed all-feature baseline gives the more informative estimate of how much additional modeling helped. The rejected candidates and the failure of a simple sample-size doubling put limits on any general claim about larger models.

The remaining question is whether the improvement persists prospectively. The development period had been revisited, the August 21 replay was retrospective, and the final release had only one scored live day at this cutoff. A direct follow-up is to compare the two slots on the same **resolved** rounds, with release identities, reused files and submission status retained. That comparison can use official NCORR and NMMC together. Keeping the fitted weights fixed across those submissions gives changes in the live scores a clearer interpretation.

## Evidence, reproduction and references

The underlying scores accompanying this report can be checked without a Numerai account or access to training data. In the weekly CSV, calculate the arithmetic mean of each score column over all 189 rows. Count weeks with `main_ncorr > baseline_ncorr` to reproduce the win count. Group by the year or quarter of `date` before taking the mean to reproduce Figure 1. For drawdown, start the cumulative weekly sum at zero and take the largest gap below its running maximum.

| Record | What can be verified |
|---|---|
| [Experiment matrix](evidence/experiment_summary.csv) | Candidate identity, phase, dates, counts, and mean CORR/NCORR. An empty development cell indicates that no development result is recorded for that candidate. |
| [Weekly historical comparison](evidence/weekly_comparison.csv) | Matched stock counts, full-period means, wins, annual and quarterly differences, variability and drawdown. |
| [Paired intervals](evidence/paired_intervals.csv) and [August 21 replay](evidence/august21_replay.csv) | Exact comparator, metric and interval for each resampling result, plus the separate extra-week sensitivity check. |
| [Live ledger](evidence/live_rounds.csv) and [competition receipts](../numerai_submissions/README.md) | Selected and carried submissions, acceptance counts, scoring date and progress, provisional scores, and rounds with local files only. |
| [Baseline code and data provenance](../XinchenGeng_1116baseline/README.md) and [O3 methods and artifacts](../optimized_model_round1399/README.md) | Frozen data splits, model parameters, sampling, historical scoring and published prediction audits for the earlier stages. |

**Method references.** Numerai documents the [Classic dataset](https://docs.numer.ai/numerai-tournament/data), [neutral scoring and live score maturity](https://docs.numer.ai/numerai-tournament/scoring), and [submission and carry-forward rules](https://docs.numer.ai/numerai-tournament/submissions). The primary tree implementation follows the gradient-boosted decision-tree framework described by Ke et al. (2017), [*LightGBM: A Highly Efficient Gradient Boosting Decision Tree*](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree). Alternative tree families in the eight-model comparison were XGBoost and CatBoost. [Chen and Guestrin, 2016](https://arxiv.org/abs/1603.02754) · [Prokhorenkova et al., 2018](https://arxiv.org/abs/1706.09516)
