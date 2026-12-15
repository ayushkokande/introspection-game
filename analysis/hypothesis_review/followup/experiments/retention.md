# Did accuracy fall on answers the scorer could already read?

**Retrospective CPU analysis.** This prediction is written before computing the transitions. The overall gaps and the gold partition were already inspected. This is a sensitivity check on the existing ARC sample, with no new training, sampling or grading rules.

**Prediction.** On both binary tasks, the starting model will outscore Vote even when we restrict the evaluation to questions with a readable starting answer. Comparing with the untrained policy avoids attributing Gold's formatting gains to Vote. Use the primary boxed reader and repeat under the frozen loose reader. Use the original training evaluator for both sides. Do not select on either trained model's answer.

**Protocol.** Use the existing exclusions from `../../results/exposure.json` and paired training seeds from `../../experiments/greedy.md`. For each reader, form a fixed cohort of questions with a readable base answer before checking trained scores. Compute the count of base-correct answers lost, base-wrong answers corrected, and lost answers with an unreadable trained response. Their difference (lost minus corrected) over the cohort size is the accuracy loss. Report the same counts for Gold as a reference. Use exact question IDs and check full-set losses against `../../results/greedy.csv`. The cohort changes between readers.

**Decision.** Require a positive base-minus-vote loss in every seed and positive lower bounds on paired seed, question and crossed intervals under both readers on both tasks. Use the settings in `../../tests_review.py`. A nonpositive mean in either task under boxed scoring fails. Anything else is inconclusive. A pass supports a loss on previously scorable items. It cannot identify a reasoning mechanism or establish the same effect on new data.

**Cost and stops.** CPU only, 0 GPU hours (`../../evidence.py`). No model run or smoke needed. Stop on mismatched IDs, scoring, inconsistent full-cohort totals or a missing pair.
