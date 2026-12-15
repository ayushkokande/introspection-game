# Sources for the paper

Paths beginning with `../` point into the parent review. Other project paths below start at the repository root. The source archive contains the inputs needed for typesetting. The data checks use the original workspace.

| Passage | Project evidence |
|---|---|
| Author, course, term and research question | `README.md`, `docs/proposal.md` |
| Abstract, majority-vote rewards on math tasks | [Zuo et al. (2025)](https://arxiv.org/abs/2504.16084), Sections 2.2 and 3, cited as `zuo2025` in [references.bib](references.bib). |
| Opening example and Table 1 | `data/arc_formats_v1/{arc4,arc2,arcyn}_eval.jsonl`, source ID `arc-test-NAEP_2000_4_S12+3`. For all five runs of the two-choice example, see `runs/arc_formats_v1_ginkgo/Qwen2.5-1.5B-Instruct/arc2/t1.0_s0.per_question.json`, `runs/arc_formats_rl_v1_ginkgo/arc2-vote-s*/post/t1_s0.per_question.json` and `runs/arc_formats_rl_v1_ginkgo/arc2-vote-s0/eval_final.jsonl`. The base and trained samples use decoding seed 0. |
| Transformations, label counts and development overlap | `scripts/prepare_arc_formats.py`, `../results/validation.json`, `../results/exposure.json`, `../results/splits.csv`, `../AUDIT.md` |
| Metrics, tied votes, score floor, training schedule and loss | `configs/arc_formats_sweep.json`, `scripts/grpo.py`, `scripts/grpo_mix.py`, `src/introspect/{lora,tasks,metrics}.py`, `../results/training.csv`, `../results/health.csv`, `runs/arc_formats_rl_v1_ginkgo/*/args.json` |
| Paired analyses and intervals | `../tests_review.py`, `../evidence.py`, `../experiments/greedy.md`, `../experiments/unanimity.md`, `../experiments/scale.md`. Differences come from unrounded values. Seed intervals use Student's t. The joint intervals resample rows and columns, preserving within-pair comparisons. |
| Abstract and Table 2, initial discrimination and size sensitivity | `runs/arc_formats_v1_ginkgo/e4_report.{json,txt}`, `../results/format_gaps.csv`, `../results/scale.csv`, `scripts/loose_reader.py` |
| Abstract and Table 3, binary losses, loose scoring and alternative evaluator | `../results/greedy.csv`, filtered to `train_eval` and `strict` unless stated. The alternate greedy path uses `sweep_post`. See `../results/validation.json` and `../AUDIT.md` for mismatched greedy keys. |
| Abstract and Figure 1, seed variation, collapse counts, original decision thresholds and four-choice uncertainty | `../results/health.csv`, `../results/arms.csv`, `../results/contrasts.csv`, `../results/validation.json`, `runs/arc_formats_rl_v1_ginkgo/arc_rl_report.txt` |
| Figure 2, agreement and remaining groups with reward variation | `runs/arc_formats_rl_v1_ginkgo/arcyn-{vote,gold}-s*/train_log.jsonl`, `../results/probes.csv`, `../results/arms.csv`. Agreement is the training reward only under Vote. |
| Table 4, conditional error rates, follow-up AUROC and incomplete verification sampling | `../results/error_rates.csv`, `../results/unanimity.csv`, `../results/unanimity_by_seed.csv`, `../results/training.csv`. Rates are means of per-run fractions. |
| Figure 3 and reversal counts | [make_figures.py](make_figures.py) reads the base sample above and `runs/arc_formats_rl_v1_ginkgo/arc2-{gold,vote}-s*/post/t1_s0.per_question.json`. [figure_data.json](figure_data.json) stores question order, answers for the example, and the grid. Codes +1, 0 and −1 mean unanimously correct, no readable unanimity and unanimously wrong. |
| Formatting gains and multiple boxes | `../results/partition.csv`, `../results/greedy.csv`, `../results/boxes.csv`, `../verify.py` |
| Section 7, readability control | [Five paired results](../followup/controls.csv) for `cohort=retained` and [seed intervals](../followup/summary.json) under `verification.comparisons.retained.combined`. Four Vote runs used one answer on all 294 questions. |
| Random rewards and mixed labels | `../results/health.csv`, `../results/arms.csv`, `../results/contrasts.csv`, `runs/arc_formats_rl_v1_ginkgo/arc_rl_report.txt`, `scripts/grpo_mix.py` |
| Scope of checks, availability and proposed controls | `../results/checkpoints.csv`, `../RUNS.md`, `../experiments/controls.md`, `../experiments/size_training.md` |

The nine literature entries in [references.bib](references.bib) link to the papers cited in the manuscript. External papers supply context. All project results come from the local files listed here.
