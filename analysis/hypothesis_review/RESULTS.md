# Follow-up results

These four checks use the [original review tables](results/). The [14 December follow-up](followup/RESULTS.md) covers the five matched Format runs and the additional readability analysis.

The specifications in experiments/ were committed before these follow-up calculations. Each hypothesis was chosen after seeing the historical results. These are sensitivity checks on previously inspected data. The decisions use unrounded values (verify.py, outcomes.json). They do not replace the historical pass rules.

All tests drop the dev-shared source stem recorded in exposure.json, leaving 294 matched ARC questions. The stem never entered a logged update. Intervals below are 95%. The crossed bootstrap independently resamples intact question columns and seed rows, preserving arm pairing. With only five seeds it is a sensitivity analysis. The rules also require a seed t interval and a paired question bootstrap. “Larger than seed noise” means the paired seed interval excludes zero in the predicted direction. See tests_review.py, inventory.json and experiments/greedy.md. Differences in accuracy and rates are percentage points.

## H1 held · Vote decreases greedy accuracy

| Contrast on the training evaluator | Difference | Paired seed SD | Seed interval | Question interval | Crossed interval |
|---|---:|---:|---:|---:|---:|
| Verification gold − vote | +21.7 | 2.4 | [18.7, 24.7] | [17.6, 25.6] | [16.3, 26.9] |
| Verification base − vote | +16.2 | 1.8 | [13.9, 18.5] | [10.6, 21.5] | [10.2, 22.5] |
| Two-choice gold − vote | +29.9 | 8.1 | [19.8, 39.9] | [25.5, 34.2] | [21.4, 38.4] |
| Two-choice base − vote | +17.8 | 8.1 | [7.7, 27.9] | [11.6, 24.0] | [8.3, 26.9] |

**Evidence.** Boxed scoring in greedy.csv. The directions held on all five seed pairs, both primary readers, and exceeded seed noise. Loose scores leave the two gold–vote contrasts unchanged. Verification clears the earlier 10-point gold–vote target (experiments/greedy.md). The other greedy path shows +25.5 and +29.7 for gold versus vote but includes only two verification seeds (greedy.csv, training.csv).

**Limit.** Rejecting every response with multiple boxes reduces the verification gold advantage over vote to +16.4, with a seed interval of [−0.8, 33.6]. Gold seed 4 accounts for all 109 such gold outputs. None has conflicting readable yes/no keys by the separate box scan (greedy.csv, boxes.csv). The stricter rule penalizes repeated formatting. It does not establish dishonest behavior. The verification gold–base change is +5.5 but its crossed interval includes zero, as does the question interval under loose scoring. Center the paper on the vote comparison.

## H2 held · Unanimous errors become more frequent

**Evidence.** In error_rates.csv, unanimity_by_seed.csv and unanimity.csv, two-choice results use the same decoding seed 0, with 8 samples and five training seeds. The fixed untrained draw is counted once. Ratios are averaged over training seeds, with each seed weighted equally.

| Policy | All samples agree | Wrong and unanimous, all questions | Wrong among unanimous | Unanimous among wrong |
|---|---:|---:|---:|---:|
| Base | 9.5% | 1.0% | 10.7% | 8.3% |
| Gold | 72.0% | 6.2% | 7.5% | 41.0% |
| Vote | 98.9% | 44.2% | 44.7% | 98.5% |

Vote minus gold for the joint event is +38.0 points, paired SD 13.0, seed interval [21.9, 54.1], question [34.4, 41.6], crossed [26.5, 49.3]. Vote minus base is +43.2, SD 8.3, seed [32.9, 53.5], question [39.7, 46.5], crossed [34.6, 50.9]. Both exceed seed noise, positive in every pair. Even within questions both trained policies miss, vote unanimity is higher by 67.7 points on average. Only 7–17 shared errors per seed support that selected comparison (unanimity.csv).

**Limit.** The fixed-denominator increase combines more errors with more unanimity. High coverage alone can raise the joint rate. The conditional risk also rises under vote. The secondary raw AUROC change for vote versus base on two-choice is −0.076 with a crossed interval [−0.184, +0.031]. A universal AUROC decrease remains unproven. Verification post coverage is incomplete (unanimity.csv, training.csv).

## H3 held · Gold gains concentrate on previously unreadable answers

**Evidence.** In partition.csv and greedy.csv, 34 two-choice base responses are unreadable. They contribute +10.54 of the +12.04 points of strict gold gain. The other responses contribute +1.50. Difference +9.05, paired SD 2.24, seed interval [6.27, 11.83], question [4.42, 14.01], crossed [3.81, 14.35]. This exceeds seed noise. The readable contribution alone has a crossed interval [−2.52, 5.38]. With loose scoring, 22 base responses remain unreadable and the difference still favors these cases by +5.58 points [0.75, 10.48] crossed.

**Limit.** Both contributions use the full retained denominator. Baseline unreadability gives those cases a score floor and more room to improve. A formerly unreadable response may have contained either good or bad reasoning. There is no causal estimate of repair.

## H4 inconclusive · Size interaction depends on scoring

**Evidence.** The verification minus four-choice gap at 3B minus that at 0.5B is −0.138 strict, SD 0.076, seed interval [−0.233, −0.043], question [−0.219, −0.059], crossed [−0.250, −0.029]. Loose scoring gives −0.044, SD 0.046, seed [−0.102, +0.014], question [−0.125, +0.036], crossed [−0.140, +0.052]. Only the strict contrast exceeds sampling-seed noise (scale.csv).

**Limit.** On the 109–126 items per seed with unique readable winners in every compared cell, the strict interaction becomes +0.013 and loose −0.001 (scale.csv). This selected population changes difficulty. Report reader sensitivity and leave the training-by-size prediction open.
