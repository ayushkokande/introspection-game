# Checkpoint packaging and verification

All commands below use the local CPU. Run them from `analysis/hypothesis_review/checkpoint_submission/` unless otherwise indicated. The training jobs predate this export. No new optimization, GPU job or sampling study was launched. Use [the manifest](agreement-checkpoints/manifest.json) for source hashes, revisions, seeds and training arguments. See [DECISIONS.md](DECISIONS.md) for retention choices.

| Command | Inputs and checks | Seeds | GPU hours |
| --- | --- | --- | ---: |
| `python -B analysis/hypothesis_review/checkpoint_submission/collect.py "$ARC_RUN_DIR" -- ssh [pinned project connection options] "$PROJECT_HOST"` from the repository root | Read-only SHA-256 and tar stream from the original ARC project. Keep `backup/SHA256SUMS` and `backup/<run>/lora.pt` on this Mac. The sandbox blocked the first connection. The approved transfer verified every file. | As in the E4 inventory rows | 0 |
| `python -B build.py` | Read only finished E4, Format and E5 runs. Verify identities where present, compare source digests, validate the archived answer keys, export float32 tensors, compare the bytes after loading and test the ZIP. | All saved training seeds in the inventory | 0 |
| `HF_HUB_OFFLINE=1 python -B check_loading.py` | Load each pinned base once in CPU float32. Compare final-token logits on the first evaluation prompt with and without each adapter. Require all logits finite and a nonzero change. [Per-run checks](loading_checks.json). | All checkpoints, no draws | 0 |
| `python -B companion.py` then `python -B -m zipfile -e release/Agreement-code.zip checks` and `cd checks/agreement && python -B replay.py --paper` | Verify the source ZIP manifest. Update just the companion copy. Offline replay and source/PDF checks passed. See `checks/replay.log`. | Archived responses only | 0 |
| `python -B verify_release.py` | Extract to an empty temporary folder. Run `python -B evaluate.py --verify`, `--list` and `--run arcyn-vote-s0 --offline --out results/example` from the extracted checkpoint folder. Compare the answer key, code hashes, archive coverage and [validation record](verification.json). | Vote seed 0, first question, greedy CPU generation, batch 1 | 0 |

The first ZIP test reproduced the archived key before the larger model's load checks had finished and could not read their report. The check was repeated after that file was complete. The example checks restoration. Its archived prediction is wrong on that question. No full model evaluation was repeated.

## Grader files

Use [the checkpoint ZIP](release/Agreement-checkpoints.zip) with [the companion code ZIP](release/Agreement-code.zip). The [outer hashes](release/SHA256SUMS) cover both archives. For hosting, [the unpacked checkpoint directory](agreement-checkpoints/) contains the same release files, with [instructions](agreement-checkpoints/README.md) and a [run index](agreement-checkpoints/inventory.csv). Keep the raw backup and local check directories private.
