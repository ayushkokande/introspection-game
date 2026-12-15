# ARC results and reproduction

[Home](../../README.md) · [Experiment timeline](../../docs/roadmap.md) · [Illustrated guide](../../output/pdf/Agreement-and-accuracy-experiment-guide.pdf) · [Code guide](../../scripts/README.md)

**Latest result, 14 December 2026** · In [all five verification pairs](followup/RESULTS.md#verification-control), Format scored higher than Vote and repeated its most common answer less often. The [course paper](paper/paper.pdf) includes all five pairs. The [original report](REPORT.md) covers the earlier two-pair snapshot.

## Which numbers should I use?

| Question | Read | Source |
| --- | --- | --- |
| How much accuracy did Vote lose? | [H1 and its intervals](RESULTS.md) | [Greedy comparisons](results/greedy.csv) |
| Was the model repeating one answer across different questions? | [Original collapse rule](PROJECT_SUMMARY.md#learning-and-measurement) | [By reward](results/arms.csv) · [By run](results/health.csv) |
| Did all eight samples agree on a wrong answer to the same question? | [H2 and the denominator choices](RESULTS.md) | [Rates](results/error_rates.csv) · [Per seed](results/unanimity_by_seed.csv) · [Contrasts](results/unanimity.csv) |
| How much of Gold’s gain came from initially unreadable answers? | [H3 and the scoring check](RESULTS.md) | [Contributions](results/partition.csv) · [Multiple boxes](results/boxes.csv) |
| Did the initial gap between formats depend on model size? | [H4 and reader sensitivity](RESULTS.md) | [Original gaps](results/format_gaps.csv) · [Size comparison](results/scale.csv) |
| Can missing answer boxes explain Vote’s losses? | [Readability check](followup/RESULTS.md) | [Answer transitions](followup/transitions.csv) |
| How does Vote compare with readability alone? | [Completed Format control](followup/RESULTS.md#verification-control) | [Per seed](followup/controls.csv) · [Intervals](followup/summary.json) |

### Reading the tables

- **Formats.** `arcyn` asks whether a proposed answer is correct, `arc2` offers two choices and `arc4` offers four. The separate `yesno` pilot used StrategyQA.
- **Cohorts.** The original evaluation had 295 questions. The [overlap check](results/exposure.json) removed one question that shared its stem with development. Use `retained` for the 294-question comparison in the guide. The original collapse counts use all 295.
- **Signs and units.** In [greedy.csv](results/greedy.csv), filter to `evaluator=train_eval` and `reader=strict` for the main comparison. The mean is left minus right. Multiply fractions by 100 for percentage points. A positive Base minus Vote means Vote lost accuracy.
- **Uncertainty.** `t_low/high` vary training seeds, `q_low/high` vary questions, and `cross_low/high` vary both. Training seeds and decoding seeds refer to different sources of variation.

## How the files fit together

The [review results](results/) describe the original audit. The [follow-up](followup/RESULTS.md) adds three Format runs and a check on retained answers. The earlier files preserve the information available when each claim was made.

| Purpose | Files |
| --- | --- |
| Study design | [Hypotheses](HYPOTHESES.md) · [Plan](PLAN.md) · [Protocols](experiments/) · [Decisions](DECISIONS.md) |
| Evidence and limitations | [Audit](AUDIT.md) · [Claim ledger](CLAIM_LEDGER.md) · [Decisions from unrounded results](results/outcomes.json) |
| Run inventory | [Overview](results/inventory.json) · [Training](results/training.csv) · [Generation passes](results/passes.csv) · [Checkpoints](results/checkpoints.csv) |
| Input checks | [Splits](results/splits.csv) · [Validation](results/validation.json) · [Sampling checks](results/sampling_checks.json) |
| Training and evaluation | [Development probes](results/probes.csv) · [Original contrasts](results/contrasts.csv) · [Sampling](results/sampling.csv) · [Confidence](results/confidence.csv) |
| Calibration | [Per run](results/calibration.csv) · [By reward](results/calibration_arms.csv) · [Agreement bins](results/reliability.csv) |
| Follow-up design | [Retention](followup/experiments/retention.md) · [Format](followup/experiments/verification.md) · [Decisions](followup/DECISIONS.md) |
| Manuscript | [PDF](paper/paper.pdf) · [LaTeX](paper/paper.tex) · [Figure inputs](paper/figure_data.json) · [Sources](paper/SOURCES.md) · [Build instructions](paper/RUNS.md) |

## Reproduce the analysis

The [original run log](RUNS.md) and [follow-up run log](followup/RUNS.md) record separate workflows. The commands below run on CPU from the repository root. They use the [project environment](../../README.md#run-the-tests) and the original local inputs.

| Local input, excluded from Git | Needed for |
| --- | --- |
| `data/` including `review_v1/` and `arc_formats_v1/` | Question IDs, answer keys and split checks |
| `runs/` including the original ARC, sweep, pilot and archived S1 files | Training logs, sampled responses, predictions and checkpoint checks |
| `dist/all-tasks-burst.tgz` | Source hashes for the historical S2 runs |
| `analysis/hypothesis_review/followup/runs/arcyn-format-s{2,3,4}/` | The additional Format runs |

**Check existing files without rewriting them.** This checks saved transitions, loss accounting, the first two controls and planned configuration differences against the original ARC records.

```bash
python -B analysis/hypothesis_review/followup/verify.py
```

**Rebuild the tables.** Use a separate working copy with the complete inputs if you want to keep the saved outputs untouched. The first command regenerates `results/`. The next recomputes `followup/controls.csv`, `transitions.csv` and `summary.json`. Confirm the output reports `missing seeds []` for the full five-pair comparison.

```bash
sh analysis/hypothesis_review/reproduce.sh
python -B analysis/hypothesis_review/followup/analyze.py
python -B analysis/hypothesis_review/followup/verify.py
```

The original [configuration preview](followup/prepare.py) is for planning before the additional runs exist. It stops if it finds completed outputs. Use `analyze.py` for the completed study.
