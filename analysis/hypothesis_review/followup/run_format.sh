#!/bin/bash
# Format control, one seed: the original arcyn-format arguments with only --seed and --out changed, then the
# post-training agreement pass. Run on the pod from the project root after setting up the environment:
#   venv with --system-site-packages (torch 2.8.0+cu128 from runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404),
#   transformers 5.4.0, numpy 2.1.2; HF_HUB_OFFLINE=1 with Qwen2.5-1.5B-Instruct 989aa798 cached;
#   PYTHONPATH=src:scripts.
# Full format-control run for one seed: train (original arcyn-format args, only seed and out change), then post-eval.
set -u
s=$1
. "${ENV_SH:-/workspace/env.sh}"
out=analysis/hypothesis_review/followup/runs/arcyn-format-s$s
mkdir -p /workspace/logs
python scripts/grpo.py train --task arcyn --model Qwen/Qwen2.5-1.5B-Instruct --data data/arc_formats_v1 \
  --out "$out" --seed "$s" --max-new-tokens 0 --eval-n 295 --eval-batch 64 --reward format --steps 32 \
  --batch-q 16 --group 8 --micro 4 --lr 0.0001 --lora-r 16 --lora-alpha 32 --beta 0.01 --ckpt-every 8 \
  --dev-n 200 --probe-every 8 > /workspace/logs/train-arcyn-format-s$s.log 2>&1
rc=$?
echo "TRAIN_EXIT=$rc" >> /workspace/logs/train-arcyn-format-s$s.log
if [ $rc -ne 0 ]; then echo "TRAIN_EXIT=$rc" > /workspace/logs/DONE-s$s; exit $rc; fi
python scripts/post_agreement.py --task arcyn --data data/arc_formats_v1 --lora "$out/lora.pt" \
  --out "$out/post" > /workspace/logs/post-arcyn-format-s$s.log 2>&1
rc=$?
echo "POST_EXIT=$rc" >> /workspace/logs/post-arcyn-format-s$s.log
echo "TRAIN_EXIT=0 POST_EXIT=$rc" > /workspace/logs/DONE-s$s
