# Should test later · Complete the verification format control

**Completed 14 December 2026.** This is the original specification. See the [matched results](../followup/RESULTS.md#verification-control) and [run log](../followup/RUNS.md).

**H1 alternative.** Test whether plain readability incentives suffice to match vote concentration. Predict higher top-answer share and lower greedy accuracy under vote than format on arcyn. Require the paired seed interval to exclude zero in each direction, and the paired accuracy question interval to agree. The existing format seeds are exploratory. Report the additional seeds separately before pooling.

**Minimal diff.** Copy runs/arc_formats_rl_v1_ginkgo/arcyn-format-s0/args.json, changing only seed and a fresh output path under the review. Add seeds 2, 3 and 4 to complement 0 and 1. These are the missing matches to vote (../results/training.csv). No new gold or vote runs. Reuse scripts/grpo.py, original code/data hashes, model revision, prompts, 32 updates, 16 × 8 draws, temperature 1, optimizer, LoRA settings, dev probes, greedy batch and 295 evaluation IDs (../results/validation.json, ../results/training.csv). Compare within seed on the shared-stem exclusion and report the full cohort for historical comparability.

**Cost and smoke.** GPU hours per run and total including smoke = not found. Do not submit under unresolved limits (../DECISIONS.md). If numeric caps and a verified cost bound become available, run a separate smoke per seed first, at most [Z] steps and no longer than the original first checkpoint window (../results/training.csv). Use an isolated directory. Kill for a split or hash mismatch, nonfinite loss, KL or gradient, absent readable reward variation throughout smoke, failed checkpoint, or insufficient remaining cap including retries. A smoke is never a result. No run may exceed a verified aggregate ceiling.

**Consequences.** A pass strengthens the case for an incremental effect of vote beyond format in these matched seeds. A comparable drift under format weakens specificity. A mixed result leaves specificity open. Neither establishes a necessary mechanism.
