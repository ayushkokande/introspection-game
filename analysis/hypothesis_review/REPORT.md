# When agreement becomes the reward

**After 32 GRPO updates with LoRA on Qwen2.5-1.5B-Instruct, majority-vote reward reduced greedy accuracy relative to the untrained model by 16.2 percentage points on ARC yes/no verification and 17.8 points on two-choice ARC across five matched training seeds.** [Training settings](training.csv) · [Paired scores](greedy.csv)

## What changed after revalidation

Vote rewards matching the sampled majority. Gold rewards the correct answer. I reproduced the original 295-question ARC comparisons. For the follow-up tests I excluded one stem shared with dev, leaving 294 questions. No training update used that stem. The same evaluation questions had already informed the project, so these are retrospective checks. [Audit](AUDIT.md) · [Exposure](exposure.json) · [Test decisions](outcomes.json)

**Keep the comparison with both baselines.** Gold beat vote by 21.7 points on verification and 29.9 on two-choice. Four-choice gold also led, but its original 95% interval across seeds spanned −1.9 to +54.3 points. Drop the claim that answer count determines collapse. The partial-label rescue failed, and training at one size cannot show whether smaller models benefit more. [Paired scores](greedy.csv) · [Original contrasts](contrasts.csv) · [Claim ledger](CLAIM_LEDGER.md)

I excluded the historical TriviaQA pilot from clean evidence because training and evaluation overlap. Full early math benchmark outputs and the ARC adapters were unavailable locally. [Split audit](splits.csv) · [Run inventory](PROJECT_SUMMARY.md)

## Ranked hypotheses and outcomes

1. **Vote training hurts binary ARC accuracy — held.** Every matched seed favored both baselines under strict and loose scoring. The 95% intervals resampling seeds and questions put the strict losses at 10.2–22.5 points for verification and 8.3–26.9 for two-choice. [Greedy comparisons](greedy.csv)
2. **Vote increases unanimous errors — held.** On two-choice ARC, all eight samples agreed on a wrong answer on 44.2% of questions under vote, 6.2% under gold and 1.0% under base. This uses one shared decoding seed. [Error rates](error_rates.csv) · [Per-seed counts](unanimity_by_seed.csv)
3. **Gold gains concentrate on unreadable base answers — held.** On two-choice ARC, 34 such responses accounted for 10.54 of the 12.04 points gained. How much came from improved reasoning remains unresolved. [Partition](partition.csv) · [Greedy comparisons](greedy.csv)
4. **The initial format gap varies with size — inconclusive.** The interaction cleared sampling-seed noise only under strict scoring. [Size comparison](scale.csv)

## Compute and next experiments

The CPU audit, checkpoint checks and follow-ups used **0 GPU hours**. Remaining hours [X], spending ceiling [Y] and smoke limit [Z] were **not found**. No training launched. A full rerun reproduced the analysis files byte for byte. [Run log](RUNS.md)

First, complete verification format-only seeds 2–4 to isolate the contribution of agreement beyond readability. Next, compare vote against matched untrained baselines at 0.5B and 3B. GPU-hour costs for both are **not found**. [Control spec](experiments/controls.md) · [Size spec](experiments/size_training.md)

## Open questions

What are the current GPU balance, authorized ceiling and maximum smoke steps? Does the course require training across sizes for a negative result?
