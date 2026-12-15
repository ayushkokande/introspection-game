# Experiment selection

**Original plan, 12 December 2026.** The [verification control](followup/RESULTS.md#verification-control) was completed on 14 December. The [experiment timeline](../../docs/roadmap.md) tracks the remaining questions.

The audit precedes these predictions. They were designed after seeing historic outcomes. The first review commit freezes the analysis rules before the extra tests, so their results are robustness checks of existing runs.

| Priority | Spec | What it decides | GPU hours |
|---|---|---|---|
| Must test | [Greedy comparisons](experiments/greedy.md) | H1 and H3 share a single pass over saved greedy text | 0 |
| Must test | [Unanimous errors](experiments/unanimity.md) | H2 uses existing post samples | 0 |
| Should test | [Scale interaction](experiments/scale.md) | H4 uses saved untrained answers | 0 |
| Should test later | [Verification control](experiments/controls.md) | Complete only the missing format seeds | not found |
| Could test later | [Training by size](experiments/size_training.md) | Test the original size prediction at the endpoints | not found |

Select all CPU work, including the pilot checkpoint audit. Cost source is inventory.json. No billable experiment has a verifiable cost ceiling or permitted smoke duration (DECISIONS.md). The control has priority over training by size because it fills the closest missing counterfactual to the headline. No new mixture sweep is necessary to adjudicate the existing rescue prediction.
