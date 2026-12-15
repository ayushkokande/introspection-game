#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --requeue
set -euo pipefail
: "${RUN_ID:?set RUN_ID}" "${RUN_CONFIG:?set RUN_CONFIG}"
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH=src:scripts
if [ -n "${IMAGE:-}" ]; then
  overlay_args=()
  if [ -n "${OVERLAY:-}" ]; then overlay_args=(--overlay "$OVERLAY:ro"); fi
  singularity exec --nv --bind /scratch "${overlay_args[@]}" "$IMAGE" /bin/bash -c '
    set -euo pipefail
    source /ext3/env.sh
    export PYTHONPATH=src:scripts
    python scripts/run_prepared.py --config "$RUN_CONFIG" --run-id "$RUN_ID" --backend local --execute
  '
else
  python scripts/run_prepared.py --config "$RUN_CONFIG" --run-id "$RUN_ID" --backend local --execute
fi
