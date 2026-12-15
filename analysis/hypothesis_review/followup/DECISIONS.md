# Follow-up decisions

The existing GPU rules stay in force. No current balance [X], aggregate limit [Y], maximum smoke steps [Z] or per-job GPU-hour costs were found. Historical project allocations do not establish any of them. Work here is restricted to local file analysis and configuration validation. No model generation, training, cluster submission or GPU smoke test.

Start with the existing [verification control](../experiments/controls.md) and the new [retention check](experiments/retention.md). Keep both separate from the paper and the original review. Treat the retention result as retrospective. The two already-observed format runs are only a preview of the comparison. Keep the missing runs separate from them before showing pooled estimates. Hold the original pass rules fixed.

Use the historical run settings in the local `runs/arc_formats_rl_v1_ginkgo/arcyn-format-s0/args.json` file for dry-run configurations and validate the trainer argument parser without entering training. No changes to the trainer. No new seed is counted as completed from a manifest or smoke test.

14 Dec: limits for the Format control were set. The RunPod balance was $51. The ceiling for this control was $20, enforced by an automatic pod stop 7 hours after creation (at most about $10 at the price obtained). The smoke limit was one update per seed. The additional runs use torch 2.8.0+cu128 because the original dev build was not available on the image. `compare_job` in [prepare.py](prepare.py) accepts that build for the additional Format runs only, and still requires identical code, data, transformers and numpy. The pre-written analysis and decision rule were otherwise unchanged.
