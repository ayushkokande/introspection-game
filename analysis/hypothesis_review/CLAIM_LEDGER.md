# Claim ledger

**12 December 2026.** The evidence below uses the original [review tables](results/). See the [14 December supplement](followup/RESULTS.md#claim-ledger-supplement) for the completed verification control and the readability check.

Strength refers to the scoped evidence. “Strong” requires consistency across repeated seeds and questions for the stated sample or a directly checked fact about the files. “Moderate” has a material measurement or generalization limit. “Weak” is suggestive. “Unsupported” includes contradicted and untested claims. All training statements below concern Qwen2.5-1.5B-Instruct with the saved settings unless specified (training.csv). The final column supplies replacement wording for softened claims.

| Claim | Evidence (file path) | Strength | Caveat | Keep / soften / drop |
|---|---|---|---|---|
| Small models have few competing answers and gain most from training, potentially matching a larger base | docs/proposal.md, training.csv, runs/step0_v2/auroc_groups.txt | unsupported | No cross-size trained comparison. Majority headroom is a different quantity. | Drop as a finding. Retain the question. |
| Initial AUROC predicts RL gains across families or tasks | runs/step0_v2/auroc_groups.txt, contrasts.csv, format_gaps.csv | unsupported | Restricted variation, old outcome-dependent filtering, no matched training across families. | Drop |
| Agreement discriminates correct GSM8K majorities | runs/step0_v2/auroc_groups.txt, sampling.csv | moderate | Full historical draws unavailable. | Soften to “Historical unconditional GSM8K AUROC was 0.895–0.915 across the measured models.” |
| Task matters more than size, independently of temperature | dist/progress_deck_v4.pptx, sampling.csv | weak | E3 confounds task and content. Single sampling seed and reader effects. | Soften to “The exploratory grid varies by dataset, size, temperature and reader.” |
| Yes/no makes agreement weaker | format_gaps.csv, runs/arc_formats_v1_ginkgo/e4_report.txt | unsupported | Direction differs across model sizes. | Drop |
| Equal initial AUROC rules out differences in error detection | format_gaps.csv, confidence.csv | unsupported | A null interval does not establish equivalence. | Drop |
| The original pilot establishes vote harm on all tasks | runs/smoke/report.txt, splits.csv | unsupported | One seed. TriviaQA overlap. | Drop |
| Corrected pilots demonstrate label-free failure everywhere | health.csv, contrasts.csv, probes.csv | weak | GSM8K vote is close to gold, no test evaluation. | Soften to “In dev pilots, vote repeats a key on StrategyQA and TriviaQA, and certainty also fails on ARC through unreadability.” |
| Gold beats vote on ARC verification and two-choice | contrasts.csv, arms.csv | strong | Strict greedy metric, previously used items, shared optimizer. | Keep within this experiment |
| Vote harms accuracy versus the untrained base on both binary tasks | contrasts.csv, health.csv | strong | Binary tasks differ in information and difficulty. | Keep within this experiment |
| Four-choice gold reliably beats vote and base | contrasts.csv | weak | Gold–vote seed interval and gold–base question interval include zero. | Soften to “Four-choice gold beats vote in the observed seeds, with highly variable gaps.” |
| Vote collapse depends on answer count | arms.csv, exposure.json, runs/arc_formats_rl_v1_ginkgo/arc_rl_report.txt | weak | Primary rule missed. Boundary case and few matched seeds. | Soften to “At ≥90% top share, vote crossed in 5/5 verification, 4/5 two-choice and 2/5 four-choice runs.” |
| Gold prevents collapse in general | arms.csv, health.csv | moderate | Finite runs, balanced binary labels, one horizon. | Soften to “No observed gold run reached the collapse cutoff at update 32.” |
| Vote agreement is necessary for concentration | health.csv, contrasts.csv | unsupported | Format-only gets to 88.5% on verification. Two control seeds. | Drop |
| Short answers or zero-variance groups explain collapse | health.csv, probes.csv | unsupported | Gold also shortens and maintains accuracy. Association cannot identify the mechanism. | Drop |
| A quarter of labels prevents four-choice collapse | arms.csv, contrasts.csv, scripts/grpo_mix.py | unsupported | mix4 crossed in 3/5. A null accuracy gap does not show equivalence. | Drop |
| mix2 beats mix4 or defines a label threshold | contrasts.csv, training.csv | unsupported | Three overlapping seeds. Large paired variability. | Drop |
| Gold boosts strict binary accuracy over base | contrasts.csv | strong | Includes improved extraction. | Keep as strict accuracy |
| Gold improves reasoning beyond answer formatting | runs/arc_formats_rl_v1_ginkgo/arc_rl_report.txt, health.csv | weak | Readable-both selects on trained output. Multiple boxes are allowed. | Soften to “Greedy scores include answer-format changes. The reasoning contribution is unresolved.” |
| Gold always lowers agreement AUROC | confidence.csv, sampling.csv | unsupported | Verification mean rises. Other formats saturate. | Drop |
| Vote makes errors harder to flag | confidence.csv, training.csv | moderate | Conditional error population changes after training. Verification has incomplete coverage. | Soften to “In sampled vote adapters most incorrect majorities were unanimous.” |
| Agreement is a calibrated probability or a universal confidence reward | confidence.csv, src/introspect/metrics.py | unsupported | Ranking and calibration differ. No calibrated probability elicited. | Drop |
| These experiments establish superiority to a published method | docs/proposal.md, scripts/grpo.py, training.csv | unsupported | Adapted rewards, limited settings and label access differ. | Drop |
| H1 held. Vote loses to both comparators on the reduced binary tasks | greedy.csv, experiments/greedy.md | strong | Both primary readers, positive intervals, all seeds. Rejecting every multi-box answer weakens verification gold. | Keep for the specified readers |
| H3 held. Most two-choice gold gain occurs on baseline-unreadable questions | partition.csv, greedy.csv | strong | Partition is descriptive. The share due solely to repair is unknown. | Keep |
| Verification gold gives a reliable extra gain beyond extraction | greedy.csv, partition.csv | unsupported | Crossed interval for the readable contribution includes zero. | Drop |
| H2 held. Vote raises wrong unanimity per two-choice ARC question | unanimity.csv, unanimity_by_seed.csv, experiments/unanimity.md | strong | Conditional on the common decoding draw. The same question can be wrong under both policies. | Keep for this sampling setting |
| H4 inconclusive. The pre-training size interaction survives both readers | scale.csv, experiments/scale.md | weak | Loose-reader intervals cross zero. Common unique-winner subset erases strict separation. | Soften to “The strict size interaction is sensitive to extraction and tie handling.” |
