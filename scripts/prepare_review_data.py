"""Build a separate, audited data snapshot from existing local files; no downloads."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from introspect.integrity import deduplicate_exact, deduplicate_trivia, read_jsonl, validate_disjoint
from introspect.tasks import TASKS


def prepare(source: Path, out: Path) -> dict:
    if out.exists():
        raise ValueError(f"{out} already exists; use a new directory to preserve provenance")
    raw = read_jsonl(source / "trivia_train.jsonl") + read_jsonl(source / "trivia_eval.jsonl")
    rows = deduplicate_trivia(raw, drop_conflicting_ids=True)
    texts_by_id = {}
    for r in raw:
        texts_by_id.setdefault(r["qid"], set()).add(" ".join(r["question"].split()))
    conflicts = sorted(k for k, v in texts_by_id.items() if len(v) > 1)
    order = np.random.default_rng(0).permutation(len(rows))
    replacements = {
        "trivia_eval.jsonl": [rows[i] for i in sorted(order[:300])],
        "trivia_train.jsonl": [rows[i] for i in sorted(order[300:])],
    }
    for task in TASKS:
        if task != "trivia":
            name = f"{task}_train.jsonl"
            original = read_jsonl(source / name)
            unique = deduplicate_exact(original)
            if len(unique) != len(original):
                replacements[name] = unique
    report = {}
    for task in TASKS:
        tr = replacements.get(f"{task}_train.jsonl")
        ev = replacements.get(f"{task}_eval.jsonl")
        tr = tr if tr is not None else read_jsonl(source / f"{task}_train.jsonl")
        ev = ev if ev is not None else read_jsonl(source / f"{task}_eval.jsonl")
        validate_disjoint(tr, ev, task)
        report[task] = {"train": len(tr), "eval": len(ev), "overlap": 0}
    # Validate before creating anything. Untouched datasets retain byte-identical copies.
    out.mkdir(parents=True)
    source_hashes = {}
    for path in sorted(source.glob("*.jsonl")):
        source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.name in replacements:
            (out / path.name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in replacements[path.name]))
        else:
            shutil.copyfile(path, out / path.name)
    manifest = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(out.glob("*.jsonl")))
    (out / "MANIFEST").write_text(manifest)
    (out / "MANIFEST_tasks").write_text(manifest)
    provenance = {"version": "review-v1", "source_hashes": source_hashes,
                  "trivia_excluded_conflicting_ids": conflicts, "trivia_split_seed": 0, "changed_files": sorted(replacements), "split_unit": "unique question", "audit": report}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/review_v1"))
    args = ap.parse_args()
    print(json.dumps(prepare(args.source, args.out), indent=2))


if __name__ == "__main__":
    main()
