#!/bin/bash
#SBATCH --job-name=step0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --requeue
#
# Step 0 for one model: generate, then analyse. Safe to requeue after a
# preemption: finished batches are kept and only unfinished ones are redone.
#
# Submit from the repository root:
#
#   sbatch --account=<account> --partition=<gpu partition> \
#          --export=ALL,MODEL=Qwen/Qwen2.5-0.5B-Instruct scripts/slurm/step0.sbatch
#
# Variables (pass with --export):
#   MODEL      Hugging Face model name (required)
#   OUT        output directory (default runs/step0)
#   CONFIG     config file (default configs/step0.yaml)
#   EXTRA      extra arguments for "generate", e.g. "--splits gsm8k_dev --passes greedy seed0"
#   IMAGE      Singularity image; if set, the job runs inside it
#   OVERLAY    overlay file made by setup_env.sbatch (used with IMAGE, mounted read-only)
#
# The question sets in data/ must be present (scripts/prepare_data.py); the job checks
# them against data/MANIFEST before it starts.

set -euo pipefail
: "${MODEL:?set MODEL to a Hugging Face model name}"
export MODEL OUT="${OUT:-runs/step0}" EXTRA="${EXTRA:-}" CONFIG="${CONFIG:-configs/step0.yaml}"
cd "${SLURM_SUBMIT_DIR:-.}"

run='
set -euo pipefail
export PYTHONPATH=src
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
(cd data && sha256sum -c --quiet MANIFEST)
python scripts/step0.py --config "$CONFIG" --out "$OUT" generate --model "$MODEL" $EXTRA
python scripts/step0.py --config "$CONFIG" --out "$OUT" analyze --model "$MODEL"
'

if [ -n "${IMAGE:-}" ]; then
  singularity exec --nv --bind /scratch ${OVERLAY:+--overlay "$OVERLAY:ro"} "$IMAGE" /bin/bash -c "
    source /ext3/env.sh
    $run"
else
  bash -c "$run"
fi
