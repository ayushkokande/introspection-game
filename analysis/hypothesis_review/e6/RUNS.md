# E6 run log

All commands below run from the repository root on CPU. The [frozen sweep config](../../../configs/e6_trivia_sweep.json) selects questions with seed 0 and uses sampling seeds 0–4, temperature 1.0 and 8 responses per question. [Judge settings](../../../runs/e6_trivia_v1/judged/judges.json) and [the evaluator](../../../scripts/judge_agreement.py) define scoring. The evaluator draws 2,000 paired bootstrap resamples per model and seed using RNG seed 3 for 95% percentile intervals. [Validation](validation.json) records these settings. No new generations, judge calls, training or GPU allocations were needed. Prior sweep costs are outside this log. Remaining GPU balance for this step was not found.

```sh
A=analysis/hypothesis_review/e6
python -B "$A/prepare.py"
PYTHONPATH=src:scripts python -B scripts/judge_agreement.py evaluate --out "$A" > "$A/evaluate.log"
python -B "$A/verify.py"
python -B "$A/package.py"
```

| Step | Inputs, seeds and outcome | New GPU hours |
| --- | --- | ---: |
| Prepare | Deterministic join and source checksum checks. Repeated with additional code and evaluation hashes. [Input checks](input_checks.json) | 0 |
| Evaluate | Saved sweep and bootstrap settings above. [Full report](e6_report.json) | 0 |
| Verify | Same bootstrap stream. Checked archived exact scores, threshold, label counts and agreement results. Repeated to record seed SD and the exploratory subset. [Validation](validation.json) | 0 |
| Package and replay | Same evaluation and verification in a clean extraction with no weights. [Archive check](replay_checks.json) | 0 |

The [independent check](verify.py) uses the evaluator's answer grouping and recalculates AUROC by counting positive–negative pairs at every possible agreement level. Its question resamples match the original stream. [Per-seed output](by_seed.csv) includes valid draw counts and changes in agreement and correctness.

For standalone replay, extract `E6-replay.zip`. From its `e6-replay` directory use the versions in `requirements.txt` and run `python -B replay.py`. The [package builder](package.py) includes the evaluation dependencies and reference tables. Replay requires no connection to Google Sheets, cluster access or model download.
