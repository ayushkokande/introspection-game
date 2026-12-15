# Run log

All commands ran from the supplied working tree's root. The commands below use `A=analysis/hypothesis_review`. Scripts are in that directory. The CSV and JSON outputs listed below are in [results/](results/). The [follow-up log](followup/RUNS.md) covers the later Format runs. No model served, no samples generated, no new optimizer step, cluster job, paid request or accelerator used. Total GPU hours **0**, remaining [X] **not found**, cap [Y] **not found**, smoke limit [Z] **not found** (inventory.json, outcomes.json, DECISIONS.md). GPU smoke requirements therefore never arose. No current balance can be derived from historical billed usage. The launch plan and deferrals are in PLAN.md.

| Command | Inputs and configuration | Seeds | GPU hours | Result |
|---|---|---|---:|---|
| `python -B "$A/evidence.py"` | Existing runs/* metadata and args, no inference | none | 0 | inventory.json, passes.csv, training.csv |
| `python -B "$A/audit.py"` | Project data, manifests, trainer provenance, rollout logs, greedy scores. Original settings per training.csv | all recorded, S1 replay 0, dev split 20261202, bootstrap 0 | 0 | splits.csv, validation.json, health.csv, probes.csv, contrasts.csv |
| `python -B "$A/checkpoints.py"` | All available ckpt.pt and lora.pt pairs, CPU map, weights-only, no forward pass | saved seed 0, no draws | 0 | checkpoints.csv |
| `python -B "$A/sampling.py"` | configs/{agreement_sweep,arc_formats_sweep}.json, local pilot and E4 post texts, original readers | recorded sampling seeds per passes.csv, bootstrap 0 | 0 | sampling.csv, format_gaps.csv, sampling_checks.json |
| `python -B "$A/diagnostics.py"` | Audit tables, logs and dev probes. Exact binomial and paired discordance checks | all available, no new draws | 0 | arms.csv, exposure.json, confidence.csv |
| `python -B "$A/tests_review.py" greedy` | experiments/greedy.md, strict, loose, offered-key and multi-box variants | matched 0–4, alternate verification path 0–1 | 0 | H1 and H3 held, greedy.csv, partition.csv |
| `python -B "$A/tests_review.py" unanimity` | experiments/unanimity.md, base and post groups | 0–4 training, 0–1 for verification, decoding 0 | 0 | H2 held, unanimity.csv, unanimity_by_seed.csv |
| `python -B "$A/tests_review.py" scale` | experiments/scale.md, same source questions across endpoint sizes and formats | sampling 0–4 | 0 | H4 inconclusive, scale.csv |
| `python -B "$A/verify.py"` | Unrounded decision checks, agreement bins and independent box scans | existing only | 0 | outcomes.json, error_rates.csv, boxes.csv, calibration.csv, calibration_arms.csv, reliability.csv |
| `sh "$A/reproduce.sh"` | Full rerun of the above in dependency order, with before/after checksum comparison in the invoking process | same as above | 0 | All CSV and JSON outputs byte-identical |

The scripts use the existing Python environment and the project source in src/ and scripts/. Version details are in inventory.json and the per-run provenance files. The S1 replay settings come from runs/s1code.tgz. The dev seed is from scripts/grpo.py. All follow-up resampling uses 2,000 paired draws and 95% intervals, question RNG 0, independent seed-row RNG [0, 1] (evidence.py, tests_review.py). Commands are reproducible with `sh analysis/hypothesis_review/reproduce.sh` from the original workspace. Inputs outside the review were deliberately excluded from these commits.

**Development attempts.** The same CPU commands and costs above also cover an initial audit.py parse failure on Unicode line separation, the subsequent corrected replay, an audit rerun checking archived source hashes, and a diagnostics.py retry to select health rows when computing discordant pairs. Both errors were in review code. JSONL parsing now splits on the record delimiter. Earlier diagnostic tables were regenerated. Inspection of the tree, slides, archived source, command output and formatting checks involved no experimental runs.
