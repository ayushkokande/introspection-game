# Where the binary ARC losses occur

**Next run the verification readability control if GPU limits permit.** The [prepared configurations](control_plan.json) cover seeds 2, 3 and 4. All match the [original settings](../../../runs/arc_formats_rl_v1_ginkgo/arcyn-format-s0/args.json) except the seed and destination. No training, generation or GPU smoke was launched. [Run record](RUNS.md)

## Retrospective check on readable starting answers

We selected questions using the starting model alone, after the [shared-stem exclusion](../exposure.json). We then counted correct answers lost and wrong answers fixed by each trained model. Accuracy loss is the difference of those counts divided by the number of selected questions. The prediction and decision rules were saved in [the protocol](experiments/retention.md) before running the check. This is a second look at previously inspected outputs.

| Task and scoring | Questions | Starting accuracy | Vote accuracy | Loss in points | Paired seed interval | Crossed interval |
|---|---:|---:|---:|---:|---:|---:|
| Verification, boxed | 283 | 69.6% | 50.8% | 18.8 | 15.8 to 21.8 | 12.4 to 24.9 |
| Two-choice, boxed | 260 | 82.7% | 53.7% | 29.0 | 18.1 to 39.9 | 19.7 to 37.7 |
| Verification, loose | 285 | 69.8% | 50.9% | 18.9 | 16.3 to 21.6 | 12.3 to 25.3 |
| Two-choice, loose | 272 | 83.1% | 53.7% | 29.4 | 18.8 to 40.0 | 20.4 to 38.2 |

All percentages and differences use [summary.json](summary.json). The 95% intervals use the paired seed and crossed seed-and-question methods in [tests_review.py](../tests_review.py). The loose rule also reads explicit final answers outside boxes when no box occurs, so its cohort differs.

**Prediction held.** In every paired comparison the starting model beat Vote. The losses exceeded measured seed noise under both readers, and the question and crossed intervals also excluded zero. None of the lost correct answers under Vote became unreadable. For example, on the boxed two-choice subset in seed 0, the policy lost 108 correct answers and fixed 18 wrong ones. [Per-seed transitions](transitions.csv)

**Interpretation.** Failure to return a readable key cannot account for these lost answers. A readable answer can still be a guess or a repeated key. The results cannot identify a change in reasoning. The selected base answers were easier to score and had higher initial accuracy. The paper's [full-set comparison](../greedy.csv) remains primary.

## Verification control preview

Format gives credit to any readable answer. Vote gives credit only to answers matching the group's most frequent readable choice. Here are the existing matched results on the 294 retained questions from [controls.csv](controls.csv).

| Training seed | Format accuracy | Vote accuracy | Format top answer share | Vote top answer share |
|---|---:|---:|---:|---:|
| 0 | 67.7% | 50.0% | 52.4% | 100.0% |
| 1 | 60.2% | 50.0% | 88.4% | 100.0% |

**Inconclusive.** Format scored higher and repeated one answer less often in both pairs. Its mean accuracy advantage was 13.9 points, but the paired seed interval ran from −33.6 to +61.5 points. The top-share interval also includes zero. Two pairs give little precision about new training runs. The question-only interval holds the same models fixed and cannot resolve that uncertainty. [Interval details](summary.json)

## What to run next

1. **Complete the matched control.** Use [control_plan.json](control_plan.json) with the [original smoke and cost rules](../experiments/controls.md). The file records parsed arguments for the main jobs only. The dry run checked source and data hashes and replayed the matched prompt sequences. The historic training revision is unverified. The sweep revision is a reference. Current GPU balance, authorized ceiling, smoke step limit and run costs are not found. Both the cost and the smoke requirement must be satisfied before any training. Keep smoke outputs separate and record usage in [RUNS.md](RUNS.md).
2. **Recheck unanimity across decoding seeds if the original adapters are recovered.** Additional sampling can test stability of [the observed error rates](../error_rates.csv). The [training inventory](../training.csv) shows the ARC adapters are missing locally. The current data do not permit this test. No extra sampling is included in the control configurations.
3. **Defer the [size comparison](../experiments/size_training.md)** unless the paper needs evidence about how model size changes the effect of training. The starting models were measured at multiple sizes, but only the middle size was trained.

After completing the controls, rerun the analysis and verification commands in [RUNS.md](RUNS.md) from the repository root. The report in [summary.json](summary.json) separates the old pairs from the additional pairs before pooling when coverage is complete. Do not treat the exposed controls as new independent evidence.

## Claim ledger supplement

| Claim | Evidence | Strength | Caveat | Decision |
|---|---|---|---|---|
| Vote lost accuracy on both binary ARC subsets that the starting scorer could read | [Transitions](transitions.csv), [intervals](summary.json) | Strong within this sample | Retrospective subset defined by starting answers | Keep as sensitivity check |
| Missing boxes explain the loss of previously correct answers under Vote | [Transitions](transitions.csv) | Unsupported | Lost answers had readable keys | Drop |
| Agreement specifically causes greater repetition than readability incentives | [Matched controls](controls.csv), [intervals](summary.json) | Weak | Two pairs, large variation | Soften to “Both observed Vote runs repeated a single answer more often than their matched Format runs.” |
