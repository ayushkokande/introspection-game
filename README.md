# When agreement becomes the reward

**Can a language model improve its accuracy by rewarding answers that match its own majority vote?**

[Edit the paper in LaTeX](analysis/hypothesis_review/paper/paper.tex) · [Overleaf source ZIP](analysis/hypothesis_review/paper/paper-source.zip) · [Paper PDF](analysis/hypothesis_review/paper/paper.pdf)

[Illustrated experiment guide (PDF)](output/pdf/Agreement-and-accuracy-experiment-guide.pdf) · [Experiment timeline](docs/roadmap.md) · [Results and checks](analysis/hypothesis_review/README.md) · [Code guide](scripts/README.md)

We sampled eight answers to each question. Before training, the fraction that agreed with the winner helped identify correct answers on GSM8K. When we rewarded matching the winner during training, the model sometimes learned to give the same answer to almost every question.

## What we found

On ARC-Challenge, we asked the same science questions in three formats. These are mean greedy accuracies on 294 retained questions after 32 GRPO updates with LoRA on Qwen2.5-1.5B-Instruct. Each training condition used five seeds. Base is the instruction-tuned model before our training.

| Question format | Base | Gold | Vote | Format |
| --- | ---: | ---: | ---: | ---: |
| Yes/no verification | 67.0% | 72.5% | 50.8% | 68.3% |
| Two choices | 73.1% | 85.2% | 55.3% | — |
| Four choices | 69.7% | 71.8% | 45.6% | — |

**Gold** rewards the correct answer. **Vote** rewards matching the most frequent readable answer. **Format** rewards any readable answer. We ran the matched Format control only on yes/no verification.

**14 December 2026** · Format beat Vote in all five matched runs by an average of **17.5 percentage points**. In every pair, Vote also repeated one answer more often. The added incentive to agree mattered in this setting. The mechanism and how well this transfers to other models remain open.

[Accuracy comparisons](analysis/hypothesis_review/results/greedy.csv) · [Five matched controls](analysis/hypothesis_review/followup/RESULTS.md#verification-control) · [Per-seed results](analysis/hypothesis_review/followup/controls.csv)

## Where to start

| I want to… | Start here |
| --- | --- |
| Understand how the question changed | [Original proposal](docs/proposal.md) → [E0 through E4 and follow-ups](docs/roadmap.md) |
| Read the formal write-up | [Course paper](analysis/hypothesis_review/paper/paper.pdf) including all five Format controls and [follow-up details](analysis/hypothesis_review/followup/RESULTS.md) |
| Reproduce the ARC study offline | [Submission instructions](submission/README.md) for the extracted archive. Build it locally with `python scripts/package_submission.py` using the original ARC data and runs. |
| Trace a number to the underlying data | [Analysis index](analysis/hypothesis_review/README.md) and [paper sources](analysis/hypothesis_review/paper/SOURCES.md) |
| Find a command, reward or metric | [Scripts by task](scripts/README.md), [model code](src/introspect/) and [configurations](configs/) |

## Repository layout

```text
docs/                         Proposal, experiment timeline and run instructions
output/pdf/                   Illustrated guide to the experiments
analysis/hypothesis_review/   Reports, protocols and CPU analysis
  results/                    Original review tables and validation records
  followup/                   Readability checks and the five Format runs
  paper/                      Manuscript, figures and source archive
configs/                      Model revisions and experiment settings
scripts/                      Data preparation, evaluation, training and Slurm jobs
src/introspect/               Shared model, scoring and dataset code
tests/                        Local checks for the code and experiment design
```

## Run the tests

From the repository root, use Python 3.10 or later. The tests run locally with synthetic inputs and small randomly initialized models.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,llm]"
python -m pytest -q
```

You can read the saved summaries without downloading model weights. Recomputing the analyses requires the original datasets, run logs and archived inputs, which are excluded from Git. See the [reproduction instructions](analysis/hypothesis_review/README.md#reproduce-the-analysis).

---

Ayush Kokande · NYU CSCI-GA 3033-125 · RL with Foundation Models · Fall 2026
