# Where the binary ARC losses occur

**The verification readability control is complete (14 Dec).** Format seeds 2, 3 and 4 ran with the [prepared configurations](control_plan.json), which match the original local settings (`runs/arc_formats_rl_v1_ginkgo/arcyn-format-s0/args.json`) except the seed and destination. The prediction held on all five matched pairs. [Results below](#verification-control), [run record](RUNS.md)

## Retrospective check on readable starting answers

We selected questions using the starting model alone, after the [shared-stem exclusion](../results/exposure.json). We then counted correct answers lost and wrong answers fixed by each trained model. Accuracy loss is the difference of those counts divided by the number of selected questions. The prediction and decision rules were saved in [the protocol](experiments/retention.md) before running the check. This is a second look at previously inspected outputs.

| Task and scoring | Questions | Starting accuracy | Vote accuracy | Loss in points | Paired seed interval | Crossed interval |
|---|---:|---:|---:|---:|---:|---:|
| Verification, boxed | 283 | 69.6% | 50.8% | 18.8 | 15.8 to 21.8 | 12.4 to 24.9 |
| Two-choice, boxed | 260 | 82.7% | 53.7% | 29.0 | 18.1 to 39.9 | 19.7 to 37.7 |
| Verification, loose | 285 | 69.8% | 50.9% | 18.9 | 16.3 to 21.6 | 12.3 to 25.3 |
| Two-choice, loose | 272 | 83.1% | 53.7% | 29.4 | 18.8 to 40.0 | 20.4 to 38.2 |

All percentages and differences use [summary.json](summary.json). The 95% intervals use the paired seed and crossed seed-and-question methods in [tests_review.py](../tests_review.py). The loose rule also reads explicit final answers outside boxes when no box occurs, so its cohort differs.

**Prediction held.** In every paired comparison the starting model beat Vote. The losses exceeded measured seed noise under both readers, and the question and crossed intervals also excluded zero. None of the lost correct answers under Vote became unreadable. For example, on the boxed two-choice subset in seed 0, the policy lost 108 correct answers and fixed 18 wrong ones. [Per-seed transitions](transitions.csv)

**Interpretation.** Failure to return a readable key cannot account for these lost answers. A readable answer can still be a guess or a repeated key. The results cannot identify a change in reasoning. The selected base answers were easier to score and had higher initial accuracy. The paper's [full-set comparison](../results/greedy.csv) remains primary.

## Verification control

Format gives credit to any readable answer. Vote gives credit only to answers matching the group's most frequent readable choice. Matched results on the 294 retained questions from [controls.csv](controls.csv). Seeds 0 and 1 were seen before this check was written; seeds 2 to 4 are the additional runs.

| Training seed | Format accuracy | Vote accuracy | Format top answer share | Vote top answer share |
|---|---:|---:|---:|---:|
| 0 | 67.7% | 50.0% | 52.4% | 100.0% |
| 1 | 60.2% | 50.0% | 88.4% | 100.0% |
| 2 | 73.8% | 50.0% | 50.7% | 100.0% |
| 3 | 70.1% | 50.0% | 58.5% | 100.0% |
| 4 | 69.7% | 54.1% | 51.4% | 93.9% |

For reference, the untrained model scores 67.0% on the same questions ([greedy.csv](../results/greedy.csv)).

| Seeds | Format − Vote accuracy, points | Paired seed interval | Question interval | Vote − Format top share, points | Paired seed interval |
|---|---:|---:|---:|---:|---:|
| 0–1 (seen) | 13.9 | −33.6 to 61.5 | 9.7 to 18.0 | 29.6 | −199.5 to 258.6 |
| 2–4 (additional) | 19.8 | 9.7 to 30.0 | 15.9 to 23.8 | 44.4 | 33.9 to 55.0 |
| 0–4 (combined) | 17.5 | 11.2 to 23.8 | 14.4 to 20.5 | 38.5 | 19.4 to 57.6 |

**Prediction held.** The protocol in [verification.md](experiments/verification.md) required positive lower limits for both paired seed intervals and the accuracy question interval on the combined retained sample. All three are positive, and they are positive on the three additional seeds alone. Format beat Vote in every pair, and Vote repeated one answer more often in every pair. [Interval details](summary.json)

**Interpretation.** Rewarding a readable answer did not reproduce Vote's accuracy loss or its near-total repetition. Format runs stayed near the untrained model's accuracy (68.3% mean over five seeds against 67.0%). One Format run (seed 1) still reached 88.4% on a single answer, so readability pressure can push toward repetition, but less than agreement did in these pairs. The result supports an effect of the agreement reward beyond readability in this setting (Qwen2.5-1.5B, yes/no ARC, 32 updates). It does not identify the mechanism.

**Differences from the original runs.** The additional runs used torch 2.8.0+cu128 on a RunPod A100-SXM4-80GB instead of torch 2.8.0.dev20250319+cu128 on the original pod. Code and data hashes, transformers, numpy and the model revision match. The first training batch of each additional Format run matched its Vote run exactly: the same 16 prompts, all 128 sampled answers and the same step-1 metrics. The untrained development probe also matched the original (70.5% accuracy, 97.5% readable). Later steps can still differ numerically between builds. The provenance check in [prepare.py](prepare.py) accepts this torch build for the additional Format runs only.

## What to run next

1. **Done: the matched control.** Format seeds 2 to 4 ran on 14 Dec, each after a separate one-step smoke kept in `runs/smoke/`. Cost and usage are in [RUNS.md](RUNS.md). The adapters of these three runs were kept (`runs/arcyn-format-s{2,3,4}/lora.pt`).
2. **Recheck unanimity across decoding seeds if the original adapters are recovered.** Additional sampling can test stability of [the observed error rates](../results/error_rates.csv). The [training inventory](../results/training.csv) shows the ARC adapters are missing locally. The current data do not permit this test. No extra sampling is included in the control configurations.
3. **Defer the [size comparison](../experiments/size_training.md)** unless the paper needs evidence about how model size changes the effect of training. The starting models were measured at multiple sizes, but only the middle size was trained.

The analysis and verification commands in [RUNS.md](RUNS.md) were rerun after the control. [summary.json](summary.json) reports the seen pairs, the additional pairs and the pooled result separately. The seen pairs are not new independent evidence.

## Claim ledger supplement

| Claim | Evidence | Strength | Caveat | Decision |
|---|---|---|---|---|
| Vote lost accuracy on both binary ARC subsets that the starting scorer could read | [Transitions](transitions.csv), [intervals](summary.json) | Strong within this sample | Retrospective subset defined by starting answers | Keep as sensitivity check |
| Missing boxes explain the loss of previously correct answers under Vote | [Transitions](transitions.csv) | Unsupported | Lost answers had readable keys | Drop |
| Rewarding agreement causes more repetition and lower accuracy than rewarding readability alone | [Matched controls](controls.csv), [intervals](summary.json) | Moderate: five matched pairs, prediction written before the three additional runs | One model, one task, 32 updates; different torch build for the additional runs; one Format run still reached 88.4% on one answer | Keep as “In all five matched pairs, Vote scored lower (17.5 points on average, 95% seed interval 11.2 to 23.8) and repeated one answer more often (38.5 points, 19.4 to 57.6) than Format.” |
