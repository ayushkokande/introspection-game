# Experiment timeline

[Home](../README.md) · [Illustrated guide](../output/pdf/Agreement-and-accuracy-experiment-guide.pdf) · [Analysis index](../analysis/hypothesis_review/README.md) · [Code guide](../scripts/README.md)

**14 December 2026.** The original [proposal](proposal.md) asked whether smaller models could learn from their own confidence. We first measured when agreement predicted correctness. The training experiments then asked what happened when we made agreement the reward.

The labels follow the original experiment records. E identifies the main studies, S the training pilots and L the local pilot. The PDF page numbers refer to the illustrated guide.

## 1. Does agreement identify correct answers?

| Study | What we learned | Where to look |
| --- | --- | --- |
| **E0** · Baselines · pp. 3–4 | Voting beat greedy decoding on GSM8K for all five models. Agreement AUROC ranged from 0.895 to 0.915. That spread was too small for the planned comparison of training gains. | [Measurement settings](../configs/step0.yaml) · [Scoring](../scripts/step0.py) |
| **E1** · Task comparison · p. 5 | The five-model ARC and StrategyQA comparison with a GSM8K reference was planned. The checkout contains a job planner and pinned models, with no completed E1 results. | [Planner](../scripts/e1_jobs.py) · [Missing inputs](../scripts/README.md#e1-status) |
| **E2** · Difficulty · p. 5 | Regrouping the math samples gave a detectable MATH level effect for two of five models. The planned threshold was three. The historical filter also depended on the correct answer. | [Grouping analysis](../scripts/auroc_groups.py) · [Audit](../analysis/hypothesis_review/AUDIT.md) |

For E0 we counted distinct readable **final answers** in each group of eight. We also counted each unreadable response as its own answer to check sensitivity. The 500-question GSM8K calibration split came from the training pool and kept cutoff selection separate from test scoring. Only aggregate E0 test results are available locally.

## 2. What happens when the vote becomes the reward?

| Study | What changed | Where to look |
| --- | --- | --- |
| **S1** · First training pilot · p. 6 | Vote lost ground on GSM8K. Gold also showed little improvement. The pilot used one seed, and the original TriviaQA split had overlap. | [Run inventory](../analysis/hypothesis_review/PROJECT_SUMMARY.md) · [Split checks](../analysis/hypothesis_review/results/splits.csv) |
| **L0** · Local pilot · p. 7 | Five small task checks finished. MATH stopped before generation. | [Local baseline](../scripts/local_baseline.py) |
| **E3** · Agreement sweep · p. 7 | Across three sizes, four tasks and three temperatures, the answer reader changed the results. Task content and answer format varied together. | [Sweep setup](agreement-sweep.md) · [Sampling results](../analysis/hypothesis_review/results/sampling.csv) |
| **S2** · Corrected training pilot · p. 8 | Twenty single-seed pilots and four zero-reward checks exposed two failures. Vote answered “Paris” on all 300 TriviaQA development items. Certainty sometimes produced unreadable outputs. | [Run settings](../configs/all_tasks_runs.json) · [Development probes](../analysis/hypothesis_review/results/probes.csv) |

## 3. Can the same science questions isolate the failure?

**E4, stage 1 · p. 9.** We presented 295 ARC questions with four choices, two choices or a proposed answer to verify. The expected weakness of yes/no agreement varied by model size and scoring rule. The formats also changed what information the model saw. [Format construction](../scripts/prepare_arc_formats.py) · [Size comparisons](../analysis/hypothesis_review/results/scale.csv)

**E4, stage 2 · pp. 10–11.** We trained Gold and Vote on all three formats with five seeds each. The original rule counted a run as collapsed when one answer appeared on at least 90% of questions. Vote crossed that threshold in 11 of 15 runs and Gold in 0 of 15. On verification, training reward rose while development accuracy fell. [Run summaries](../analysis/hypothesis_review/results/arms.csv) · [Training curves](../analysis/hypothesis_review/results/probes.csv)

## 4. Which explanations survived?

| Follow-up | Finding | Evidence |
| --- | --- | --- |
| Partial labels and random rewards · p. 12 | Four-choice training with 25% labeled prompts still collapsed in three of five runs. The 12.5% mixture and Random controls had fewer seeds. | [Paired comparisons](../analysis/hypothesis_review/results/contrasts.csv) |
| Unanimous errors · p. 13 | All eight two-choice samples agreed on a wrong answer on 44.2% of questions under Vote, versus 1.0% before training. This used one decoding seed. | [Error rates](../analysis/hypothesis_review/results/error_rates.csv) |
| Readability · p. 14 | Vote still lost accuracy on questions the starting model answered readably. Lost correct answers remained readable. | [Answer transitions](../analysis/hypothesis_review/followup/transitions.csv) |
| Format control · pp. 15–16 | All five matched pairs are complete. On verification, Format averaged 68.3% and Vote 50.8%. One Format run still answered No on 88.4% of questions. | [Five pairs and intervals](../analysis/hypothesis_review/followup/RESULTS.md#verification-control) |

The [original review](../analysis/hypothesis_review/REPORT.md) used 42 ARC training runs. Three further Format runs brought the total to 45. The original collapse counts use 295 questions. The reanalysis uses 294 after excluding [one stem also seen in development](../analysis/hypothesis_review/results/exposure.json).

## What remains open

- **Sampling stability.** The original adapters are missing locally. Repeating post-training sampling needs those adapters or new training. Verification has samples for only two Vote seeds.
- **Training across sizes.** The [0.5B and 3B comparison](../analysis/hypothesis_review/experiments/size_training.md) remains a proposal. Only 1.5B was trained in E4.
- **Generalization.** New questions and alternative distractors would help test how the result changes outside this ARC sample. The original comparison with a published training method remains open.
