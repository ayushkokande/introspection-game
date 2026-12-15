# When Agreement Becomes the Reward

[Read the revised paper](When-Agreement-Becomes-the-Reward.pdf) · [Overleaf project ZIP](When-Agreement-Becomes-the-Reward.zip) · [Body for the existing project](after-abstract.tex)

The source starts in [main.tex](main.tex). It preserves the saved title, author, preamble and abstract verbatim. The bracketed prompts in the abstract are intentional. The edited text starts with the introduction in [study.tex](study.tex). The source project uses [references.bib](references.bib) and [studies.bib](studies.bib).

## Overleaf

- **Existing project with the original figures and style.** Keep everything up to and including `\end{abstract}` in the existing main file. Replace everything after that line through the end of the file with the contents of [after-abstract.tex](after-abstract.tex). This version embeds the formatted references and ends the document. Do not append a second bibliography or end tag.
- **Fresh project.** Import the [ZIP](When-Agreement-Becomes-the-Reward.zip) using [Overleaf's project upload](https://docs.overleaf.com/managing-projects-and-files/uploading-a-project). The archive has a single root document. Edit the abstract separately in `main.tex` and the rest of the paper in `study.tex`.

Both paths compiled to the same pages using a local TeX engine and the saved abstract. The [verification](build_checks.json) applies to these local builds. An online project with later edits may paginate differently.

## Evidence map

Each row names the source of the printed numbers. Paths to training and evaluation outputs are relative to the repository root. See [result_checks.json](result_checks.json) for the numerical comparisons and [RUNS.md](RUNS.md) for reproduction.

| Manuscript material | Evidence |
| --- | --- |
| Abstract and opening example | [Original source](../paper/paper.tex), [wind and hail generations](../paper/figure_data.json) and [figure script](../paper/make_figures.py). Source question `arc-test-NAEP_2000_4_S12+3` in `data/arc_formats_v1/*_eval.jsonl`. The introduction reports retrospective accuracy changes from [greedy.csv](../results/greedy.csv). |
| Initial task sweep and format construction | `configs/agreement_sweep.json`, [sampling.csv](../results/sampling.csv) filtered to E3 at temperature 1 with both readers, `scripts/prepare_arc_formats.py`, [label counts](../results/validation.json) and [shared stem](../results/exposure.json). |
| Training and inference | `scripts/grpo.py` functions `compute_rewards`, `group_advantages` and `policy_loss`, `src/introspect/{tasks,lora}.py`, [training records](../results/training.csv), [paired resampling](../tests_review.py). |
| Ranking and greedy test scores | `runs/arc_formats_v1_ginkgo/e4_report.json`, [format contrasts](../results/format_gaps.csv), [size sensitivity](../results/scale.csv), [paired accuracy](../results/greedy.csv). The two reader interactions use the all-question rows. |
| Repetition and original prediction | `runs/arc_formats_rl_v1_ginkgo/arc_rl_report.txt`, [run details](../results/health.csv), [collapse counts](../results/arms.csv), [paired plot inputs](../paper/figure_data.json). |
| Training dynamics and controls | [Window counts](group_counts.json) from `runs/arc_formats_rl_v1_ginkgo/arcyn-{vote,gold}-s*/{samples,train_log}.jsonl`, [development probes](../results/probes.csv), [format estimates](../followup/summary.json), [answer transitions](../followup/transitions.csv), [initial readability](../results/partition.csv), [mixed reward contrasts](../results/contrasts.csv). |
| Two-choice unanimity and reversal plot | [Rates](../results/error_rates.csv), [paired differences](../results/unanimity.csv), [per-seed counts](../results/unanimity_by_seed.csv) and [reversal grid](../paper/figure_data.json). |
| Self-certainty | `scripts/score_certainty.py`, `runs/e5_certainty_v1/e5_certainty_report.json`, `runs/e5_certainty_rl_v1/e5_training_report.json` and the corresponding per-seed `args.json` files. Training success is measured separately from within-question AUROC. |
| TriviaQA and judge selection | `configs/e6_trivia_sweep.json`, `scripts/judge_agreement.py`, [human checks](../e6/validation.json), [judge contrasts](../e6/by_model.csv), [seed intervals](../e6/by_seed.csv), [replay checks](../e6/replay_checks.json). |
| Multiple boxes and reproducibility | [Box counts](../results/boxes.csv), [single-box sensitivity](../results/greedy.csv), [adapter checks](../checkpoint_submission/verification.json), [load details](../checkpoint_submission/loading_checks.json). |
