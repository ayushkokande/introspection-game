# Follow-up run log

Run from the repository root. The [control protocol](experiments/verification.md) and [retention protocol](experiments/retention.md) were written before these follow-up calculations. All figures refer to saved generations or dated configurations.

| Command | Input and seeds | GPU hours | Output |
|---|---|---:|---|
| `python -B analysis/hypothesis_review/followup/prepare.py` | Local argument, provenance and prompt replay only. Format seeds 2–4. No model run. | 0 | `control_plan.json` |
| `python -B analysis/hypothesis_review/followup/analyze.py` | Original vote and gold seeds 0–4, available format pairs 0–1, one fixed base per task, bootstrap settings in `../tests_review.py` | 0 | `controls.csv`, `transitions.csv`, `summary.json` |
| `python -B analysis/hypothesis_review/followup/verify.py` | Check strict transitions against saved correctness, recompute loss accounting, compare historical controls and verify planned config changes. Same stored seeds, no random draws. | 0 | Passed |
| `python scripts/grpo.py train` with the planned arguments except `--steps 1 --eval-n 0` and a separate output, once per seed | Smoke, Format seeds 2–4. Checks: untrained probe and step-1 batch equal to the matched Vote runs | Included below | `runs/smoke/` (not a result) |
| `bash analysis/hypothesis_review/followup/run_format.sh <seed>`, seeds 2, 3, 4 concurrently on one GPU | Training (32 updates), final greedy evaluation and post-training sampling pass | 1.9 pod-hours in total, one A100-SXM4-80GB at $1.39/h (about $2.60) | `runs/arcyn-format-s{2,3,4}`, `runs/logs`, `runs/SHA256SUMS` |
| `python -B analysis/hypothesis_review/followup/analyze.py`, then `verify.py` | Seeds 0–4 | 0 | `controls.csv`, `summary.json` (control verdict: held) |

All three commands ran again. The four generated CSV and JSON files matched byte for byte.

14 Dec: Format seeds 2–4 ran on a RunPod community A100-SXM4-80GB (image runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404, torch 2.8.0+cu128, transformers 5.4.0, numpy 2.1.2, Qwen2.5-1.5B-Instruct revision 989aa798). Per run: training 38–58 min, probes and final evaluation 12–17 min, post-training sampling 15–25 min, with three runs sharing the GPU. All runs exited 0. Outputs were copied back with checksums, the pod was stopped, and the analysis was run twice with byte-identical outputs. `verify.py` passed.

GPU-hour accounting for local file work follows `../evidence.py`. Until 14 Dec no training or smoke test was launched. The limits set for the control runs are in [DECISIONS.md](DECISIONS.md).
