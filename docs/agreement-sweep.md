# Run the agreement sweep

Approved scope: ARC, StrategyQA, TriviaQA and GSM8K; Qwen2.5-Instruct 0.5B/1.5B/3B;
100 questions per dataset, the same questions at temperatures 0.3/0.7/1.0; eight
samples per question and one sampling seed. Greedy answers run once per model/task.
28,800 sampled + 1,200 greedy outputs. No training or judge API calls.

Use the course A100 allocation first. The earlier 8–14 GPU-hour estimate is a
projection, not a measurement. Time the first cell before submitting the grid.
The first cell is Qwen 0.5B / ARC / T=1.0. It completes 100 greedy and 800 sampled
answers. After review, the same output directory can add T=0.3/0.7 without regenerating
T=1.0 or greedy answers. The new CUDA run is kept separate from the float32 MPS pilot.

## CPU setup (before GPU allocation)

Extract the bundle into a new directory. Use a Python environment with the project
LLM and development dependencies installed. The cached model revisions and prepared
question IDs are frozen under the output root. Private local research notes and
previous experiment outputs are not bundled.

```bash
export PYTHONPATH=src:scripts
python -m pytest -q
python scripts/agreement_sweep.py prepare
python scripts/agreement_sweep.py cache
```

The cache command downloads missing public model weights and records their resolved
revisions. `run` requires those cached revisions and does not download weights on a
GPU node. Rerunning `prepare` checks data and source hashes; changed source/data
requires a new output root. Do not edit source between jobs of the same run.

On the course cluster's existing Singularity setup, run the CPU commands inside the
image (without --nv), then run sbatch on the host. For example:

```bash
export IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
export OVERLAY=/scratch/$USER/overlay-15GB-500K.ext3
singularity exec --bind /scratch --overlay "$OVERLAY:ro" "$IMAGE" /bin/bash -c '
  set -euo pipefail
  source /ext3/env.sh
  export PYTHONPATH=src:scripts
  python -m pytest -q
  python scripts/agreement_sweep.py prepare
  python scripts/agreement_sweep.py cache
'
```

Verify these image/overlay paths on the target machine; they are the recorded project
setup, not newly checked machine state. Model cache storage must persist across nodes.

## First GPU job

From the bundle root on the cluster host:

```bash
mkdir -p runs/agreement_sweep_v1/slurm
sbatch --account=csci_ga_3033_125-2026fa --partition=c12m85-a100-1 \
  --export=ALL,CELL_ID=0,FIRST_CELL_ONLY=1 \
  --output=runs/agreement_sweep_v1/slurm/first-%j.out scripts/slurm/agreement.sbatch
```

For an already allocated CUDA machine with the environment active:

```bash
PYTHONPATH=src:scripts python scripts/agreement_sweep.py run --cell 0 --temperature 1.0
```

Inspect the first-cell summary, saved answers, truncation, readability and timing.
The laptop ARC pilot had 35.8% unreadable sampled answers, mostly missing boxes. A
strict score includes this format issue; do not call it reasoning accuracy alone.
If changing prompt or reader is necessary, develop the change on training/dev questions,
freeze it, and create a fresh sweep output root. Preserve the original pilot results.
Do not tune extraction against the evaluation gold answers or silently rescore old
artifacts under a different definition.

## Full grid, after inspecting the first job

The array has twelve model/task jobs, each running three temperatures and a single
greedy pass. Limit concurrency to the number of available GPUs; two is a conservative
default. The first cell's saved T=1 pass is reused. Run the CPU preparation before
submitting arrays so immutable plan creation is not concurrent.

```bash
sbatch --account=csci_ga_3033_125-2026fa --partition=c12m85-a100-1 \
  --array=0-11%2 --export=ALL,FIRST_CELL_ONLY=0 \
  --output=runs/agreement_sweep_v1/slurm/grid-%A-%a.out scripts/slurm/agreement.sbatch
```

Do not set/export CELL_ID for array submission; the script uses SLURM_ARRAY_TASK_ID.
Do not submit the same cell twice concurrently. Slurm requeues resume completed batches.
Three-hour per-job limits are operational limits, not a 36-hour spending commitment;
review measured first-job timing before submitting the array.

## Reports

Inside the Python environment:

```bash
PYTHONPATH=src:scripts python scripts/agreement_sweep.py report
```

The report includes greedy/sample/majority accuracy, readability, agreement share,
AUROC with question-bootstrap intervals and paired AUROC differences between temperatures.
Raw generations, per-question scores, seed, dtype, GPU, package versions and model
revision remain available. Incomplete cells are reported as incomplete rather than
silently counted as finished. One seed and 100 questions give exploratory evidence;
there is no claim of five-seed confirmation or a causal effect of problem format.
