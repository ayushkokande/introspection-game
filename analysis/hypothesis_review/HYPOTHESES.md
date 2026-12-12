# Ranked hypotheses for the course paper

These are retrospective hypotheses. The audit above was available when choosing them. The new tests below are fixed before computing their results. The target is a defensible negative result about optimizing confidence, with a bounded comparison to label-based RL. Only untrained discrimination can be studied across sizes here (training.csv, configs/arc_formats_sweep.json).

## 1. Vote training costs accuracy even when outputs can be read

On ARC verification and two-choice, predict gold > vote and base > vote in greedy accuracy for every matched training seed after excluding the shared dev stem, both with boxed extraction and the frozen loose reader. Require positive question and seed intervals. This distinguishes failing to improve from active degradation. The original verification margin prediction of at least 10 points for gold over vote is a useful secondary check (runs/arc_formats_rl_v1_ginkgo/arc_rl_report.txt).

**Existing support.** Strict gold minus vote is +21.7 and +30.0 points respectively. Four-choice seed uncertainty is too wide for the same inference (contrasts.csv). **Rival.** Differential answer extraction or a single evaluator could explain the gap. Regrade all responses identically, penalize ambiguous boxes and check the alternate greedy pass on matched adapters. This cannot isolate why the policy changed. [Test](experiments/greedy.md)

## 2. Optimizing consensus increases unanimous errors per question

Predict more **wrong and unanimous** groups per evaluation question under vote than under gold or the same sampling seed of the base on two-choice ARC. Require both directions across training seeds. A fixed confidence threshold would silently accept these errors.

**Existing support.** Among wrong majorities, unanimity is 98.5% under vote and 41.1% under gold (confidence.csv). The original statistic conditions on a changing set of mistakes. **Rival.** Remaining mistakes may be unusually hard even when total errors decline. Count joint events on the same denominator, then compare unanimity on questions both policies miss. Distinguish unanimous error prevalence from error risk conditional on unanimity. [Test](experiments/unanimity.md)

## 3. Most two-choice gold gain is concentrated on baseline extraction failures

Predict a larger contribution to total greedy accuracy gain from initially unreadable answers than from initially readable ones. The contrast uses a pre-training partition shared by every adapter.

**Existing support.** The overall +11.9 points is much larger than +1.8 among answers readable before and after (contrasts.csv, runs/arc_formats_rl_v1_ginkgo/arc_rl_report.txt). **Rival.** Learning could improve answers disproportionately on hard items that were also poorly formatted. Regrade with the existing loose reader, check invalid options and retain later failures. A partition cannot assign causal credit to format or reasoning. [Test](experiments/greedy.md)

## 4. The initial agreement gap changes with model size

Predict that verification minus four-choice AUROC is more negative at Qwen 3B than 0.5B on the same ARC sources, even when the frozen loose reader is applied. This addresses scale for baseline discrimination alone.

**Existing support and contradiction.** Strict gaps of +0.048 and −0.088 support the interaction direction but contradict a universal verification penalty (format_gaps.csv). **Rival.** Size-dependent boxing rates or a few ties can change rankings. Compare the signed interaction under both readers, with a common tie-free sensitivity. A single distractor draw still limits generalization. [Test](experiments/scale.md)

## Report order

Lead with the accuracy comparison and its two baselines. Use the unanimous-error result to separate agreement as a measurement from agreement as an objective. Give the baseline partition as an interpretation check. Reserve the size interaction for a secondary result. Preserve the failed primary format prediction and unsuccessful partial-label rescue even if space is tight. The controls are incomplete, so do not attribute every effect specifically to majority rewards.
