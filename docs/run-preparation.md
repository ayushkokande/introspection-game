# Prepared validation and training runs

The prepared snapshot preserves the historical data and runs. New data lives in
`data/review_v1`, and new outputs go to `runs/review_v1`. Run from the repository
(or extracted bundle) root. No command below starts a later stage automatically.

## What is prepared

| Stage | Jobs | Purpose |
|---|---:|---|
| `validate` | 1 | Qwen2.5-1.5B, GSM8K, four zero-reward updates; verify unchanged adapters and greedy outputs on 64 dev questions. |
| `pilot` | 3 | GSM8K gold/vote/random, seed 0, 32 updates, common 400-question dev set; probes at 0/8/16/24/32. Test evaluation disabled. |
| `trivia` | 4 | Corrected TriviaQA: base evaluation plus gold/vote/random, seed 0, 32 updates and a 100-question dev set. Each evaluates the same 300 unique test questions. |

All train runs use LoRA rank 16 / alpha 32, learning rate 3e-5, beta 0.001,
16 questions x 8 completions, plain T=1 sampling, and checkpoints every 4 steps.
These are diagnostic runs at the original optimizer settings, with corrected data,
seeded adapters and additional instrumentation. They are not five-seed confirmation
experiments or an attempt to tune on test accuracy.

A working estimate is 0.25–0.5 useful GPU-hours for validation, 2–4 for the three
pilots, and 1–2 for TriviaQA, including probes. These are estimates, not measurements.
The configured per-job wall limits sum to 17 GPU-hours if every job exhausts its
limit. Cluster requeues/failed node starts can add billed time. Inspect validation
runtime and the first pilot before committing the remaining jobs if cost is tight.

## Local verification and preview

Use the project's Python environment with `.[llm,dev]` installed. Preparation
itself is offline; model weights must already be cached on the compute machine,
or downloaded there before allocating the training GPU.

```bash
PYTHONPATH=src:scripts python -m pytest -q
PYTHONPATH=src:scripts python scripts/run_prepared.py --stage validate
PYTHONPATH=src:scripts python scripts/run_prepared.py --stage pilot
```

Without `--execute`, the launcher only verifies files and prints commands. It
refuses duplicate paid submissions and checks data/source hashes in the bundle.

## Course cluster

The default submission uses course account `csci_ga_3033_125-2026fa` and A100
partition `c12m85-a100-1`. The host launcher only requires standard-library Python.
For the existing Singularity environment, set these on the host before submission:

```bash
export IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
export OVERLAY=/scratch/$USER/overlay-15GB-500K.ext3
export PYTHONPATH=src:scripts
python scripts/run_prepared.py --stage validate --execute
```

After validation finishes:

```bash
python scripts/run_prepared.py --stage pilot --execute
```

The launcher checks the completed zero-reward control inside the training
environment before submitting pilots. It runs the CPU tests inside that environment
as well. Submission receipts and Slurm output are in `runs/review_v1/slurm`.
The image/overlay paths are the recorded project setup; verify that they exist on
the machine being used. No credentials, weights or environment overlay are bundled.

To time just the first pilot, use `--run-id gsm8k-gold` instead of `--stage pilot`.
Then submit the remaining runs by ID (`gsm8k-vote`, `gsm8k-random`); do not resubmit
an entire stage containing already submitted jobs. Slurm's requeue resumes the same
checkpoint. A genuinely failed/cancelled job can be explicitly resubmitted after
reviewing and moving its submission receipt aside; preserve that receipt as history.

## Already allocated CUDA machine

For an existing environment on another CUDA machine, including a user-started pod:

```bash
PYTHONPATH=src:scripts python scripts/run_prepared.py --stage validate --backend local --execute
PYTHONPATH=src:scripts python scripts/run_prepared.py --stage pilot --backend local --execute
```

Local mode executes jobs sequentially and refuses to train on CPU/MPS. It does not
create or stop a pod. The launcher does not install dependencies.

## Inspect the pilots, then stop for a decision

Inside the model environment:

```bash
PYTHONPATH=src:scripts python scripts/grpo.py curves --root runs/review_v1/pilot
PYTHONPATH=src:scripts python scripts/report_prepared.py --stage pilot
```

The report compares gold/vote/random directly, alongside each arm vs base, on the
same dev questions. Bootstrap intervals condition on this one training seed. Logs
include correct-answer availability, vote/gold advantage alignment, zero-signal
groups, KL, lengths, truncation and gradient norms. Full keys/rewards/correctness
for all training groups are saved; text examples are limited to the first group.

Do not treat a dev CI or an improving training reward as confirmation. If gold
shows no promising dev improvement, inspect curves and diagnostics before choosing
one change (e.g. steps or learning rate). If it does, specify a five-seed comparison
and a fixed confirmation evaluation before launching it. No tuning grid or
five-seed expansion is auto-submitted by this package.

The independent TriviaQA repair stage is explicitly launched after validation:

```bash
PYTHONPATH=src:scripts python scripts/run_prepared.py --stage trivia --execute
PYTHONPATH=src:scripts python scripts/report_prepared.py --stage trivia
```

TriviaQA is split on unique questions with merged aliases. One reused question ID
with conflicting wording (`trivia-bb_956`) is excluded entirely. One repeated
training question each in ARC and MATH is also removed in this snapshot, to keep
future dev splits disjoint. `data/review_v1/provenance.json` records source hashes
and changes. These exclusions were made without inspecting new model outputs.

## CPU-only reanalysis of existing results

Full E0 arrays/completions are needed on the machine running this analysis. They
are not included in the bundle. Supply their actual path; the following example
uses the existing cluster project path. Each JSON destination must be new.

```bash
export E0_DIR=/scratch/$USER/introspection-game/runs/step0_v2
PYTHONPATH=src:scripts python scripts/auroc_groups.py --out "$E0_DIR" --data data/review_v1 --population all --result runs/review_v1/auroc-all.json
PYTHONPATH=src:scripts python scripts/auroc_groups.py --out "$E0_DIR" --data data/review_v1 --population no-ties --result runs/review_v1/auroc-no-ties.json
```

The primary metric includes all groups and evaluates the original random tie-break
policy. The sensitivity analysis excludes all ties and unreadable groups without
consulting gold labels. For old arrays, tie flags are reconstructed from saved
completions. Missing/inconsistent raw records stop the analysis rather than
silently inferring ties from gold. Neither command calls a model.

To obtain direct contrasts on saved historical S1 predictions, run:

```bash
PYTHONPATH=src:scripts python scripts/grpo.py report --root /scratch/$USER/introspection-game/runs/smoke
```

This now rejects duplicate evaluation IDs, so the historical TriviaQA records
must not be included as clean held-out evidence. Other task contrasts may be
read before that rejection; preserve the original reports.
