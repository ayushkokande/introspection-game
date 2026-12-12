# Follow-up run log

Run from the repository root. The [control protocol](experiments/verification.md) and [retention protocol](experiments/retention.md) were written before these follow-up calculations. All figures refer to saved generations or dated configurations.

| Command | Input and seeds | GPU hours | Output |
|---|---|---:|---|
| `python -B analysis/hypothesis_review/followup/prepare.py` | Local argument, provenance and prompt replay only. Format seeds 2–4. No model run. | 0 | `control_plan.json` |
| `python -B analysis/hypothesis_review/followup/analyze.py` | Original vote and gold seeds 0–4, available format pairs 0–1, one fixed base per task, bootstrap settings in `../tests_review.py` | 0 | `controls.csv`, `transitions.csv`, `summary.json` |
| `python -B analysis/hypothesis_review/followup/verify.py` | Check strict transitions against saved correctness, recompute loss accounting, compare historical controls and verify planned config changes. Same stored seeds, no random draws. | 0 | Passed |

All three commands ran again. The four generated CSV and JSON files matched byte for byte.

GPU-hour accounting for local file work follows `../evidence.py`. No training or smoke test launched. GPU balance, cost and limits are not found.
