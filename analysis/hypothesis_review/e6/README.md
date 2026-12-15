# E6 · Does grouping equivalent short answers help us tell when the vote is right?

**Finding.** On these TriviaQA questions, the Qwen judge increased average agreement at every model size. The higher agreement did not consistently help distinguish correct majority answers from wrong ones. For example, on the 3B model the average winning share rose from 54.1% to 57.8%, while AUROC fell from 0.898 to 0.885. [Model means](by_model.csv) · [Decision check](validation.json)

## Check against human labels

The human marked whether two answers meant the same thing. That task is separate from deciding whether either answer is correct. The original split contains 50 development pairs and 50 test pairs. Each half contains 19 matches and 31 differences. Only BERTScore used the development labels to select a threshold. [Label counts](input_checks.json) · [Pair decisions](annotations.csv) · [Fitted threshold](e6_report.json)

The plan required at least 85% test accuracy to use a judge in the main comparison. Counts below come from [validation.json](validation.json). Judge identities are in [judges.json](../../../runs/e6_trivia_v1/judged/judges.json).

| Judge | Correct on test | False matches | Missed matches | Eligible |
| --- | ---: | ---: | ---: | --- |
| Qwen2.5-14B-Instruct | 44/50 (88%) | 0 | 6 | Yes |
| DeBERTa bidirectional entailment | 41/50 (82%) | 7 | 2 | No |
| BERTScore | 37/50 (74%) | 2 | 11 | No |

These were deliberately challenging pairs. All differed after normalization. The [pair sampler](../../../scripts/judge_agreement.py) selected half from pairs that Qwen or DeBERTa considered a match. Exact matching therefore always predicted “different.” Its 31/50 score describes this sample. The judge scores do not estimate accuracy on a random pair of outputs. [Test counts](validation.json)

**Split limitation.** One person labeled all pairs. No pair appeared twice, but 18 questions occurred in both halves. As a follow-up check, Qwen matched the human on 20 of the 22 test pairs from questions absent from development. This small subset did not determine eligibility. [Split check and exploratory counts](validation.json) · [Decisions](DECISIONS.md)

## What changed when we counted votes?

Each method used the same 100 TriviaQA questions and the same 8 responses per question at temperature 1.0 for each of 5 sampling seeds. A readable answer joins the first group whose representative it matches. The largest readable group supplies the vote. Its share of all samples measures agreement. We check its most frequent normalized answer against the gold aliases, with seeded tie breaking. Grouping can change both the share and the winning answer. AUROC measures how often a correct vote has higher agreement than an incorrect vote, with half credit for ties. [Configuration](../../../configs/e6_trivia_sweep.json) · [Evaluator](../../../scripts/judge_agreement.py) · [Independent AUROC calculation](verify.py)

**Qwen judge versus normalized exact matching.** Each row averages the seeds. The change is judge minus exact. The SD describes variation of that paired change across sampling seeds. The rightmost column counts per-seed paired question-bootstrap intervals. [Model means](by_model.csv) · [Seed results](by_seed.csv)

| Qwen2.5 model | Exact AUROC | Judge AUROC | Change | Seed SD | Intervals including zero |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 0.8429 | 0.8496 | +0.0067 | 0.0182 | 5/5 |
| 1.5B | 0.8049 | 0.8032 | −0.0017 | 0.0059 | 5/5 |
| 3B | 0.8977 | 0.8850 | −0.0126 | 0.0145 | 4/5 |
| 7B | 0.8442 | 0.8315 | −0.0127 | 0.0109 | 5/5 |

The [original experiment plan](../../../docs/experiments/E6-open-ended-judge.md) required intervals excluding zero in at least 4 of 5 seeds at 2 or more sizes to call a change. Its “no change” rule required at least 3 of 5 intervals to include zero at 3 or more sizes. The latter rule held at all 4 sizes. In total, 19 of 20 intervals included zero. The exception was 3B seed 1, with a change of −0.0245 and a 95% interval of [−0.0555, −0.0015]. [Rule evaluation](validation.json) · [Seed results](by_seed.csv)

Only at 7B did the absolute mean change exceed the sample SD of the paired changes. AUROC fell in every seed there, but each question-bootstrap interval included zero. Repeated seeds reuse questions. At 0.5B, only 4.4% of votes were correct on average, so some resamples had no correct votes. The evaluator discarded draws where either AUROC was undefined. [Model means](by_model.csv) · [Valid draws per comparison](by_seed.csv)

## How to report it

**Keep** normalized exact matching as the primary short-answer measure. Present the judge analysis as a robustness check. **Drop** the claim that semantic grouping reliably changes predictive performance here. These data leave room for small effects and do not establish equivalence, calibration, a training benefit or behavior on long answers.

Suggested wording for the paper, supported by [the validation results](validation.json) and [model means](by_model.csv) follows.

> On short TriviaQA answers, grouping equivalent responses increased the share of votes for the winning answer at every model size. Only the Qwen judge met our human-agreement criterion (44 of 50 test pairs). With that judge, 19 of 20 paired confidence intervals for the change in AUROC included zero. We found no consistent improvement in how well vote share distinguished correct answers from errors.

See [the run log](RUNS.md) for replay instructions and [the decision record](DECISIONS.md) for forecasts and limitations.
