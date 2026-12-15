#!/bin/bash
#SBATCH --job-name=e1-dev
#SBATCH --account=csci_ga_3033_125-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=8
#SBATCH --time=00:45:00
#SBATCH --array=0-19
#SBATCH --requeue
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export E1_STAGE="${E1_STAGE:-dev}" E1_N_TEST="${E1_N_TEST:-300}"
export E1_OUT="${E1_OUT:-runs/e1_v1}" E1_DATA="${E1_DATA:-data/e1_v1}"
case "$E1_STAGE" in
  dev) expected=20 ;;
  test) expected=60 ;;
  *) echo "Invalid stage $E1_STAGE" >&2; exit 2 ;;
esac
if [[ "${SLURM_ARRAY_TASK_COUNT:?}" != "$expected" ]]; then
  echo "Full $E1_STAGE array needs $expected passes; use e1_jobs.py worker for individual retries." >&2
  exit 2
fi
run='
set -euo pipefail
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1
python scripts/e1_jobs.py worker --stage "$E1_STAGE" --index "$SLURM_ARRAY_TASK_ID" \
  --n-test "$E1_N_TEST" --data "$E1_DATA" --out "$E1_OUT"
'
if [[ -n "${IMAGE:-}" ]]; then
  overlays=()
  if [[ -n "${OVERLAY:-}" ]]; then overlays=(--overlay "$OVERLAY:ro"); fi
  singularity exec --nv --bind /scratch "${overlays[@]}" "$IMAGE" /bin/bash -c "
    set -e
    source /ext3/env.sh
    $run"
else
  bash -c "$run"
fi
