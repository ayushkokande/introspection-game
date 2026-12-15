# Must test · Unanimous errors at fixed coverage of questions

**H2 prediction.** On two-choice ARC, vote has a higher fraction of all questions with unanimous wrong answers than gold and than base in every paired comparison. Both contrasts must have positive lower bounds under the three intervals specified in greedy.md. An opposite or zero mean fails. A missed precision or consistency requirement with positive means is inconclusive. No effect-size cutoff was inferred from the conditional error statistic.

**Config diff.** No generation or training. Use the per-question files checked against raw completions by ../sampling.py. Match the base in runs/arc_formats_v1_ginkgo/Qwen2.5-1.5B-Instruct with the post files in runs/arc_formats_rl_v1_ginkgo. Use temperature 1, sampling seed 0, group size 8 and the same strict reader, cap and source questions. Training seeds 0–4 on arc2 and arc4. On arcyn use only the common seeds 0–1 for vote contrasts (../results/training.csv, ../results/passes.csv). Exclude the shared stem as in greedy.md. Keep other formats secondary.

**Metrics.** Count full agreement on an incorrect majority as an event, everything else as zero. The primary denominator includes every retained item. Also report error among unanimous answers, coverage of unanimity, and paired unanimity differences among mistakes shared by both models. These are descriptive, selected subsets. A tie cannot be unanimous. Give AUROC deltas for gold and vote versus the common base draw to expose saturation, retaining all defined values.

**Cost and stop.** 0 GPU hours (../results/inventory.json), no optimizer steps. Verify question order, group size, sample seed and coverage first. Abort on mismatch or missing expected cells. Run `python -B analysis/hypothesis_review/tests_review.py unanimity` with resampling as in greedy.md.

**Report consequences.** If held, report the increased unconditional error burden with the conditional statistic secondary. If it fails, remove the unconditional claim. If inconclusive, show uncertainty and limit discussion to the observed conditional fractions. Even a pass would not establish changes in calibration across decoding seeds.
