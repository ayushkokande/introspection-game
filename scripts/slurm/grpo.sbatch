#!/bin/bash
#SBATCH --job-name=grpo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --requeue
#
# One GRPO training run (CMD=train) or one base-model evaluation (CMD=eval). Safe to requeue: training resumes
# from the last checkpoint in $OUT.
#
# Submit from the repository root:
#
#   sbatch --account=<account> --partition=<gpu partition> \
#          --export=ALL,CMD=train,TASK=arc,REWARD=vote,OUT=runs/smoke/arc-vote scripts/slurm/grpo.sbatch
#
# Variables (pass with --export):
#   CMD        train | eval (required)
#   TASK       gsm8k | arc | yesno | trivia (required)
#   OUT        output directory (required)
#   REWARD     gold | vote | random (train only)
#   MODEL      Hugging Face model name (default Qwen/Qwen2.5-1.5B-Instruct)
#   EXTRA      extra arguments for scripts/grpo.py
#   IMAGE      Singularity image; if set, the job runs inside it
#   OVERLAY    overlay file made by setup_env.sbatch (used with IMAGE, mounted read-only)
#
# The question sets in data/ must be present (scripts/prepare_tasks.py); the job checks them against
# data/MANIFEST_tasks before it starts.

set -euo pipefail
: "${CMD:?set CMD to train or eval}" "${TASK:?set TASK}" "${OUT:?set OUT}"
export CMD TASK OUT REWARD="${REWARD:-}" MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" EXTRA="${EXTRA:-}"
cd "${SLURM_SUBMIT_DIR:-.}"

run='
set -euo pipefail
export PYTHONPATH=src
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
(cd data && sha256sum -c --quiet MANIFEST_tasks)
python scripts/grpo.py "$CMD" --task "$TASK" --model "$MODEL" --out "$OUT" ${REWARD:+--reward "$REWARD"} $EXTRA
'

if [ -n "${IMAGE:-}" ]; then
  singularity exec --nv --bind /scratch ${OVERLAY:+--overlay "$OVERLAY:ro"} "$IMAGE" /bin/bash -c "
    source /ext3/env.sh
    $run"
else
  bash -c "$run"
fi
