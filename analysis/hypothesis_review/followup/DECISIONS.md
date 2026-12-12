# Follow-up decisions

The existing GPU rules stay in force. No current balance [X], aggregate limit [Y], maximum smoke steps [Z] or per-job GPU-hour costs were found. Historical project allocations do not establish any of them. Work here is restricted to local file analysis and configuration validation. No model generation, training, cluster submission or GPU smoke test.

Start with the existing [verification control](../experiments/controls.md) and the new [retention check](experiments/retention.md). Keep both separate from the paper and the original review. Treat the retention result as retrospective. The two already-observed format runs are only a preview of the comparison. Keep the missing runs separate from them before showing pooled estimates. Hold the original pass rules fixed.

Use the [historical run settings](../../../runs/arc_formats_rl_v1_ginkgo/arcyn-format-s0/args.json) for dry-run configurations and validate the trainer argument parser without entering training. No changes to the trainer. No new seed is counted as completed from a manifest or smoke test.
