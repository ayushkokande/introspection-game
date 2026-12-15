#!/bin/bash
# E5 stage B, one run on a pod: certainty reward on four-choice ARC with E4's arc4 arguments (only reward, model and
# output change). Usage: scripts/e5_train_one.sh <1.5B|3B> <seed>   or   scripts/e5_train_one.sh <1.5B|3B> base
# Set ENV_SH for a custom environment. STEPS=1 runs a separate smoke test.
set -eu
if [[ $# != 2 || ! $1 =~ ^(1\.5B|3B)$ || ! $2 =~ ^(base|[0-4])$ ]]; then
  echo "Usage: $0 {1.5B|3B} {base|0|1|2|3|4}" >&2
  exit 2
fi
size=$1; s=$2
if [[ -n ${ENV_SH:-} || -f /workspace/env.sh ]]; then
  . "${ENV_SH:-/workspace/env.sh}"
fi
export PYTHONPATH="src:scripts${PYTHONPATH:+:$PYTHONPATH}"
tag=$(echo "$size" | tr 'A-Z' 'a-z')
model=Qwen/Qwen2.5-${size}-Instruct
steps=${STEPS:-32}
root=${E5_OUT:-runs/e5_certainty_rl_v1}
if [[ "$steps" != 32 ]]; then
  [[ "$steps" == 1 ]] || { echo "STEPS must be 1 or 32" >&2; exit 2; }
  root="$root/smoke"
fi
logs=$root/logs
mkdir -p "$logs"
done_file=$logs/DONE-$tag-$s
log=$logs/$tag-$s.log
printf 'RUNNING\n' > "$done_file"
rc=0
if [ "$s" = base ]; then
  python scripts/grpo.py eval --task arc4 --model "$model" --data data/arc_formats_v1 \
    --out "$root/arc4-base-$tag" --eval-n 295 --eval-batch 64 > "$log" 2>&1 || rc=$?
else
  python scripts/grpo.py train --task arc4 --model "$model" --data data/arc_formats_v1 \
    --out "$root/arc4-certainty-$tag-s$s" --seed "$s" --max-new-tokens 0 --eval-n 295 --eval-batch 64 \
    --reward certainty --steps "$steps" --batch-q 16 --group 8 --micro "${MICRO:-4}" --lr 0.0001 --lora-r 16 \
    --lora-alpha 32 --beta 0.01 --ckpt-every 8 --dev-n 200 --probe-every 8 > "$log" 2>&1 || rc=$?
fi
echo "EXIT=$rc" >> "$log"
echo "EXIT=$rc" > "$done_file"
exit "$rc"
