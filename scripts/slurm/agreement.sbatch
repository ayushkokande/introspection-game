#!/bin/bash
#SBATCH --job-name=agreement
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --requeue
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH=src:scripts
export SWEEP_OUT="${SWEEP_OUT:-runs/agreement_sweep_v1}"
export CELL_ID="${CELL_ID:-${SLURM_ARRAY_TASK_ID:-0}}"
export FIRST_CELL_ONLY="${FIRST_CELL_ONLY:-0}"
run='
set -euo pipefail
export PYTHONPATH=src:scripts
extra=()
if [ "$FIRST_CELL_ONLY" = 1 ]; then extra=(--temperature 1.0); fi
python scripts/agreement_sweep.py run --out "$SWEEP_OUT" --cell "$CELL_ID" "${extra[@]}"
'
if [ -n "${IMAGE:-}" ]; then
  overlays=()
  if [ -n "${OVERLAY:-}" ]; then overlays=(--overlay "$OVERLAY:ro"); fi
  singularity exec --nv --bind /scratch "${overlays[@]}" "$IMAGE" /bin/bash -c "
    source /ext3/env.sh
    $run"
else
  bash -c "$run"
fi
