"""Check files or evaluate a saved ARC adapter without training. See README.md."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_files(selected=None):
    hashes = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        value, name = line.split("  ", 1)
        if name in hashes or not (ROOT / name).resolve().is_relative_to(ROOT):
            raise ValueError(f"Invalid manifest entry {name!r}")
        hashes[name] = value
    for name, value in hashes.items():
        if selected and name.startswith("weights/") and name != f"weights/{selected}.safetensors":
            continue
        if digest(ROOT / name) != value:
            raise ValueError(f"Checksum mismatch for {name}")
    runs = json.loads((ROOT / "manifest.json").read_text())
    if {f"weights/{name}.safetensors" for name in runs} != {p for p in hashes if p.startswith("weights/")}:
        raise ValueError("Incomplete adapter manifest")
    return runs


def base(run, device, offline):
    from huggingface_hub import snapshot_download
    from introspect.generate import load_model
    from introspect.lora import add_lora

    path = snapshot_download(
        repo_id=run["model"], revision=run["revision"], local_files_only=offline,
        allow_patterns=["*.json", "*.safetensors", "merges.txt", "*.jinja", "tokenizer.model"],
    )
    tokenizer, model = load_model(path, device)
    add_lora(model, run["lora_r"], run["lora_alpha"])
    model.requires_grad_(False).eval()
    return tokenizer, model


def attach(model, name, run):
    import torch
    from safetensors.torch import load_file
    from introspect.lora import load_lora_state

    path = ROOT / "weights" / f"{name}.safetensors"
    if digest(path) != run["sha256"]:
        raise ValueError(f"Unexpected adapter for {name}")
    state = load_file(path, device="cpu")
    params = dict(model.named_parameters())
    for k, value in state.items():
        if value.dtype != torch.float32 or value.shape != params[k].shape or not value.isfinite().all():
            raise ValueError(f"Invalid tensor in {name}: {k}")
    load_lora_state(model, state)
    model.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="Show checkpoint IDs")
    mode.add_argument("--verify", action="store_true", help="Check every SHA-256 without loading models")
    mode.add_argument("--run", help="One checkpoint ID from --list")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--offline", action="store_true", help="Require the pinned base in the local HF cache")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--limit", type=int, default=1, help="First N questions, or 0 for all")
    ap.add_argument("--out", type=Path, help="New output directory. Defaults to results/<run>")
    args = ap.parse_args()
    if args.list:
        for name, run in json.loads((ROOT / "manifest.json").read_text()).items():
            print(name, run["model"], "seed", run["seed"])
        return
    runs = check_files(args.run)
    if args.verify:
        print(f"Verified {len(runs)} adapters and all supporting files.")
        return
    if args.run not in runs:
        ap.error("Unknown run ID. See --list.")
    run = runs[args.run]
    if args.batch < 1 or not 0 <= args.limit <= run["eval_n"]:
        ap.error("Invalid batch or question count")
    out = args.out or Path("results") / args.run
    if out.exists():
        ap.error("Output already exists. Choose a new --out directory.")
    import torch
    import grpo

    if args.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        ap.error("CUDA mode requires a GPU with bfloat16 support. Choose --device cpu instead.")
    task = run["task"]
    items = grpo.load_items(ROOT / "data", f"{task}_eval")
    if len(items) != run["eval_n"]:
        raise ValueError("Mismatched evaluation input")
    tokenizer, model = base(run, args.device, args.offline)
    attach(model, args.run, run)
    out.mkdir(parents=True, exist_ok=False)
    grpo.evaluate(model, tokenizer, items[:args.limit or None], task, run["max_new_tokens"],
                  args.batch, out, "adapter")
    predicted = [json.loads(s) for s in (out / "eval_adapter.jsonl").read_text().splitlines()]
    ref = json.loads((ROOT / "reference.json").read_text())[args.run]
    matched = sum(row["key"] == ref[row["qid"]] for row in predicted)
    summary = dict(run=args.run, device=args.device, batch=args.batch,
                   evaluated=len(predicted), matching_keys=matched)
    print(f'{matched}/{len(predicted)} answer keys agree with the archived evaluation.')
    if args.limit == 1:
        print("Response:", predicted[0]["text"])
        print("Archived answer key:", ref[predicted[0]["qid"]])
    if len(predicted) == run["eval_n"]:
        kept = [r for r in predicted if r["qid"] not in run["exclude_from_report"]]
        summary["report_n"] = len(kept)
        summary["report_accuracy"] = sum(r["correct"] for r in kept) / len(kept)
        summary["archived_report_accuracy"] = run["report_accuracy"]
        print(f'Report subset ({len(kept)}): {summary["report_accuracy"]:.6f}, '
              f'archived {run["report_accuracy"]:.6f}')
    (out / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
