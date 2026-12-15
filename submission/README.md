# When Agreement Becomes the Reward

Ayush Kokande · New York University · CSCI-GA 3033-125 · Fall 2026

Does a model become more accurate when it learns to match its own most common answer? This archive contains the ARC-Challenge study, including all five verification controls. The original evaluation used 295 questions. The paired follow-up excludes one question whose stem also appeared in development.

## Reproduce the paper on CPU

From the extracted `agreement/` directory, use Python 3.11 or 3.12. Once the three packages below are installed the replay works offline. It needs no account, model weights or GPU. Allow about 1 GB of free disk space for unpacking and scratch files.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib
python -B replay.py
```

The replay verifies the archive checksums and works in a temporary copy. It rebuilds the three question formats, recomputes the two original reports and checks the recorded training batches, rewards, probes and final answers. It then reruns the paired analyses, the Format comparison and the figures. It stops if a check fails. The original report prints the two early Format runs before the follow-up adds the other three. The last lines should show `missing seeds []` and a match for all five pairs.

To compile a fresh PDF as well, install [Tectonic](https://tectonic-typesetting.github.io/) and run the commands below. Tectonic may need network access on its first run. The PDF check tests the numbers in the LaTeX source, page count, references, margins and embedded fonts. It writes `rebuilt-paper.pdf` in the working directory.

```bash
python -m pip install PyMuPDF
python -B replay.py --paper
```

## Find a result

| Paper passage | Files under `analysis/hypothesis_review/` |
| --- | --- |
| Question formats and removed stem | `results/exposure.json` and `results/validation.json` |
| Agreement across model sizes | `results/scale.csv` and `../../runs/arc_formats_v1_ginkgo/e4_report.json` |
| Greedy accuracy and paired intervals | `results/greedy.csv` with `train_eval`, `strict` and 294 questions |
| Original 42 training runs | `results/training.csv`, `results/health.csv` and `results/probes.csv` |
| Unanimous errors and reversals | `results/error_rates.csv`, `results/unanimity.csv` and `paper/figure_data.json` |
| Format vs Vote, all five seeds | `followup/controls.csv` with `cohort=retained` and `followup/summary.json` |
| Paper and figure source | `paper/paper.tex`, `paper/make_figures.py` and `paper/check_paper.py` |

Scores are fractions unless the column says otherwise. On verification, mean accuracy was 68.3% for Format and 50.8% for Vote. Format won all five pairs by an average of 17.5 percentage points, with a 95% paired interval across seeds of 11.2 to 23.8 points. Two pairs were seen before the follow-up rule was fixed. The other three Format runs used a different PyTorch build.

The [AI2 Reasoning Challenge](https://huggingface.co/datasets/allenai/ai2_arc) inputs in `data/review_v1/` are the training split and selected test questions. The code in `scripts/prepare_arc_formats.py` keeps four-option items and constructs the two binary versions. `arc4` means four choices, `arc2` means two choices and `arcyn` means yes/no verification. The original files under `runs/` include model outputs, per-question predictions and run settings. Analysis uses the saved predictions for sampled groups and rescoring of saved text for the reader checks. The follow-up stores seeds 2–4 separately in `analysis/hypothesis_review/followup/runs/`. Only the original two Vote seeds have post-training verification samples. All five have greedy answers.

## Optional GPU training

The original training used one NVIDIA A100 with 80 GB of memory, bfloat16, CUDA 12.8 and Transformers 5.4.0. The original PyTorch build was 2.8.0.dev20250319+cu128. The three later Format runs used 2.8.0+cu128. Both used NumPy 2.1.2. Use a compatible CUDA build of PyTorch. GPU type, package versions and decoding can affect answers. The CPU replay above uses recorded outputs so it avoids this variability.

Install the model dependencies in a separate environment. Run from `agreement/`. The optional tests use local synthetic inputs.

```bash
python -m pip install torch==2.8.0 transformers==5.4.0 numpy==2.1.2 scipy pytest
export PYTHONPATH=src:scripts
python -m pytest -q
```

The original adapters are unavailable for the first 42 runs. The three later Format adapters can be regenerated with the same recipe. This archive omits model checkpoints. The [Qwen2.5-1.5B-Instruct base model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) is the revision recorded for sampling. The original training logs record the model name only. Use the following example to recreate one vote-trained model and evaluate it. New runs go under `new_runs/` to preserve the supplied evidence.

```bash
export PYTHONPATH=src:scripts
model=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306'))")
task=arcyn
reward=vote
seed=0
out=new_runs/$task-$reward-s$seed
python scripts/grpo.py eval --model "$model" --task "$task" --data data/arc_formats_v1 \
    --out "new_runs/base-$task" --eval-n 295 --eval-batch 64
python scripts/grpo.py train --model "$model" --task "$task" --data data/arc_formats_v1 \
    --out "$out" --seed "$seed" --reward "$reward" --steps 32 --batch-q 16 --group 8 \
    --micro 4 --lr 0.0001 --lora-r 16 --lora-alpha 32 --beta 0.01 --ckpt-every 8 \
    --dev-n 200 --probe-every 8 --eval-n 295 --eval-batch 64
python scripts/post_agreement.py --model "$model" --task "$task" --data data/arc_formats_v1 \
    --lora "$out/lora.pt" --out "$out/post" --seed 0
```

Use seeds 0–4 for Gold and Vote in each format, and for Format on verification. Random used seeds 0 and 1 on verification. For the partial-label comparison use `MIX_GOLD_PER_BATCH=4 python scripts/grpo_mix.py train` with `--task arc4 --reward mix` and a separate output path. The earlier two-label pilot used 2 and seeds 0–2. Training holds out 200 questions for probes. The main paper compares greedy answers from the same evaluator in each pair.

To repeat the initial sampling study, keep the three pinned model revisions and run all nine model/format combinations. This downloads the 0.5B, 1.5B and 3B weights and requires CUDA for generation.

```bash
export PYTHONPATH=src:scripts
sweep=new_runs/sweep
mkdir -p "$sweep"
cp -R runs/arc_formats_v1_ginkgo/revisions "$sweep/"
python scripts/agreement_sweep.py cache --config configs/arc_formats_sweep.json --out "$sweep"
for cell in 0 1 2 3 4 5 6 7 8; do
    python scripts/agreement_sweep.py run --config configs/arc_formats_sweep.json --out "$sweep" --cell "$cell"
done
python scripts/arc_formats_report.py --root "$sweep"
```
