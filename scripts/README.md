# Code guide

[Home](../README.md) · [Experiment timeline](../docs/roadmap.md) · [Results and reproduction](../analysis/hypothesis_review/README.md)

Run commands from the repository root using the [project environment](../README.md#run-the-tests). The original scripts stay at their recorded paths because saved runs check source filenames and hashes.

## Find the experiment

| Study | Entry points | Settings or instructions |
| --- | --- | --- |
| E0 · greedy and sampled math answers | [step0.py](step0.py) | [step0.yaml](../configs/step0.yaml) |
| E1 · planned task comparison | [Job planner](e1_jobs.py) · [GSM8K reference](e1_gsm_reference.py) | [Pinned models](../configs/e1_models.json) · [Status](#e1-status) |
| E2 · difficulty groups | [auroc_groups.py](auroc_groups.py) | [CPU reanalysis](../docs/run-preparation.md#cpu-only-reanalysis-of-existing-results) |
| L0 · local pilot | [local_baseline.py](local_baseline.py) | Small offline sample with cached weights |
| E3 · agreement by task and temperature | [agreement_sweep.py](agreement_sweep.py) · [Loose rescore](rescore_loose.py) | [Settings](../configs/agreement_sweep.json) · [Sweep instructions](../docs/agreement-sweep.md) |
| S1 and S2 · training pilots | [Current trainer](grpo.py) · [Launcher](run_prepared.py) · [Pilot report](report_prepared.py) | [S2 settings](../configs/all_tasks_runs.json) · [Earlier validation plan](../configs/review_runs.json) |
| E4 · matched ARC formats | [Build variants](prepare_arc_formats.py) · [Sample](agreement_sweep.py) · [Stage 1 report](arc_formats_report.py) | [ARC settings](../configs/arc_formats_sweep.json) |
| E4 · training and follow-ups | [Trainer](grpo.py) · [Partial labels](grpo_mix.py) · [Post-training samples](post_agreement.py) · [Stage 2 report](arc_rl_report.py) | [Matched controls](../analysis/hypothesis_review/followup/RUNS.md) |
| E4 · visualization | [Development curves](arc_rl_figure.py) · [Final scores](arc_rl_final_figure.py) | [Manuscript figures](../analysis/hypothesis_review/paper/make_figures.py) |

The historical S1 trainer is in the local `runs/s1code.tgz` archive. The current trainer contains later fixes. The [prepared validation guide](../docs/run-preparation.md) describes a separate schedule from the completed S2 pilots.

## Find the implementation

| Task | Files |
| --- | --- |
| Build the original datasets | [GSM8K and MATH](prepare_data.py) · [Other tasks](prepare_tasks.py) · [Math split definitions](../src/introspect/data.py) |
| Check splits and duplicate questions | [Reviewed snapshot](prepare_review_data.py) · [Integrity checks](../src/introspect/integrity.py) |
| Read and score an answer | [Math answer normalization](../src/introspect/answers.py) · [Task rules](../src/introspect/tasks.py) · [Loose reader](loose_reader.py) · [Reader development samples](reader_dev_samples.py) |
| Calculate agreement, AUROC and intervals | [Metrics](../src/introspect/metrics.py) · [Baseline measurements](step0.py) · [Paired analysis](../analysis/hypothesis_review/tests_review.py) |
| Generate and update the model | [Decoding](../src/introspect/generate.py) · [LoRA](../src/introspect/lora.py) · [Rewards and GRPO](grpo.py) |
| Package or schedule a job | [Bundle builder](package_review.py) · [Slurm scripts](slurm/) · [Prepared run instructions](../docs/run-preparation.md) |

## Preview commands

These examples print help or a plan. They do not train, download weights or submit a job. The last command checks the local `data/review_v1/` snapshot.

```bash
export PYTHONPATH=src:scripts
python scripts/step0.py --help
python scripts/grpo.py --help
python scripts/e1_jobs.py plan --stage dev
python scripts/run_prepared.py --stage validate
```

## E1 status

The planner lists 20 development passes and 60 test passes. Its worker calls `scripts/e1_generate.py`, which is absent in this checkout. The task inputs under `data/e1_v1/` and the five original E0 `gsm8k_test.per_question.npz` arrays needed for the matched reference are also missing. E3 used a different design and cannot supply those results.

## Reading a saved ARC run

The directory name `arcyn-vote-s2` means verification, Vote reward, training seed 2. For a local run under `runs/arc_formats_rl_v1_ginkgo/`, start with `args.json` for settings, `train_log.jsonl` for updates, `probe_log.jsonl` for development checks and `eval_final.jsonl` for final greedy answers. Where available, `post/t1_s0.per_question.json` contains groups sampled at temperature 1 with decoding seed 0.

Format seeds 2–4 live under `analysis/hypothesis_review/followup/runs/`. For a side-by-side comparison without raw files, use [controls.csv](../analysis/hypothesis_review/followup/controls.csv) and select `cohort=retained`.
