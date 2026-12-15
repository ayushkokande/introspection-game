# Proposal: training a language model for confidence

Course project, CSCI-GA 3033-125 (RL with Foundation Models), Fall 2026.

## Idea

Confidence can be treated as a reward. This project optimises a model's confidence with RL on tasks that have a
single, verifiable correct answer, and asks what that optimisation does to the model's behaviour. The same framework
could optimise other rewards, such as output diversity on open-ended tasks; that is out of scope here.

## Question

Does explicitly optimising for confidence give a measurable benefit over not optimising it, and how does that benefit
change with model size?

The working hypothesis is not yet verified. Small models may make more errors because their output distribution is
spread almost evenly over a few candidate answers. If so, training for confidence in the correct answer should help
small models most. The result to aim for: a small model trained for confidence matches a larger model that is not.

## Requirements

- **Tasks:** benchmark-verifiable, with one correct answer, so that a benefit can be shown and not just claimed.
- **Scale:** results across several model sizes from one family. Small sizes are fine. The benefit should show a
  trend with size, for example roughly log-linear.
- **Setting:** LoRA fine-tuning, with claims scoped to LoRA.
- **Comparisons:** a naive baseline; a published 2025/2026 method for the same problem, run in the same setting; and
  our method, with an argument for why it is better.
- **Measurement:** how to measure the effect of confidence optimisation is the main open design question, and it is
  settled before any training run.
- **Compute:** course allocation, roughly LoRA on models up to 3-4B parameters with a few GPUs.
- **Deliverables:** a paper in ML-conference format and a presentation in the final class sessions (December 2026).
  A rigorous negative result is acceptable.

## Decisions (2026-11-26)

- **Lane:** confidence as an RL reward, used to raise accuracy, with no labels. We also measure what that training does
  to the model's ability to tell its correct answers from its wrong ones.
- **Claims:**
  1. A model's error-detection ability before training (AUROC of its confidence signal for predicting its own
     correctness) predicts whether a label-free confidence reward improves it, across sizes and model families.
  2. Training changes that ability, and we report the change. Both claims come from the same before/after
     measurements.
- **Rewards compared:** all use the same GRPO + LoRA setup; only the reward differs.
  - RLVR (gold labels; upper reference);
  - random reward (control);
  - TTRL (majority-vote agreement);
  - RENT (negative token entropy);
  - INTUITOR (self-certainty).
- **Benchmark:** train on GSM8K; test on held-out GSM8K and on MATH-500 (transfer).

## Decisions (2026-11-28)

- **Fixed setting, compared across models** (advice from the course instructor): the method is fixed (LoRA adapters,
  GRPO, the reward being tested) and applied to every model size and family. Other hyperparameters, such as batch
  size, may change with model size. At a given size, all arms share the same hyperparameters, and the rule for how
  they change with size is written down before the runs.
- **Adapter and training settings:** the main setting is LoRA rank 16 with alpha 32 at every model size, a KL penalty
  of 0.001 toward the frozen base model, and 32 training updates. The alternative values are run as sensitivity
  checks: 16 updates is read from the update-16 evaluation of the same runs; rank 32 is run at the largest model and
  no KL penalty at 1.5B, each on the gold and vote-share rewards with 5 seeds. The remaining training settings are
  fixed before the first training run.

- **Step 0 (measurement of untrained models, no training):**
  - models: Qwen2.5-Instruct 0.5B, 1.5B and 3B, and Llama-3.2-Instruct 1B and 3B. Two families, because of the
    random-reward confound on Qwen;
  - questions: GSM8K test, MATH-500, and 500 GSM8K train questions held out for calibration and never trained on;
  - per question: one greedy answer and 5 independent groups of 8 answers sampled at temperature 1.0;
  - measures: greedy accuracy, majority-of-8 accuracy and the gap between them, the number of distinct answers per
    group, the AUROC of agreement for predicting correctness, format-failure and cut-off rates, and throughput.

## Still open

1. The reward used for our method.
2. Which model sizes go on to training, decided after step 0.
3. The compute budget for training, from the throughput measured at step 0.
