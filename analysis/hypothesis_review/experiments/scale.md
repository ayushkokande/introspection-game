# Should test · Size interaction in untrained discrimination

**H4 prediction.** Compute AUROC(arcyn) minus AUROC(arc4) at each size, then subtract the 0.5B gap from the 3B gap. Predict a negative result under strict and loose scoring. For each reader require negative upper bounds on the question, paired sampling-seed and crossed intervals in greedy.md. A nonnegative mean under either reader fails. Negative but uncertain means are inconclusive. Keep the original intermediate size for context in ../results/format_gaps.csv.

**Config diff and fixed inputs.** No generation. Use runs/arc_formats_v1_ginkgo with configs/arc_formats_sweep.json. Keep matched source IDs, sampling seeds 0–4, prompt, group of 8, temperature 1, token cap and seeded tie policy. Exclude the common dev stem as in greedy.md. Reread the texts with scripts/loose_reader.py via native task names. Check both readers on the common subset with a readable unique winner in all compared cells within each seed. This restriction is secondary and changes the item population.

**Cost and stop.** 0 GPU hours (../results/inventory.json). No optimizer steps. Check raw group completeness, ID alignment and original strict winners before the comparison. Stop on mismatch or missing outcome class. Run `python -B analysis/hypothesis_review/tests_review.py scale`.

**Report consequences.** Retain an observed size interaction only if the primary rule holds. Failure or uncertainty limits the result to per-size estimates. A reversal after restricting ties weakens the interpretation even on a pass. This measures discrimination before training and cannot demonstrate a size trend in RL gains.
