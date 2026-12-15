"""Prepare the original E1 cohorts on CPU. Run: python scripts/e1_data.py

Only the four public, revision- and SHA-pinned parquet files can be downloaded;
--offline uses the saved source bytes or the existing HF cache. No model is loaded.
Existing files are verified, never replaced. MANIFEST covers the portable outputs;
provenance.json also pins the raw sources and identifies the historical overlap audit.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tempfile
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV, TEST, FALLBACK = 200, 300, 250
ARC_REV = "210d026faf9955653af8916fad021475a3f00453"
SQA_REV = "705562638fe1d8ca6bb98c66fc8f94d45fda8c83"
GSM_FILE = "data/gsm8k_test.jsonl"
GSM_SHA = "57c940426dd4b911aa98a1e73cb438c47634176ebbf69aaab00b15cd7564878a"


@dataclass(frozen=True)
class Pin:
    repo: str
    revision: str
    path: str
    sha256: str

    @property
    def url(self):
        return f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/{self.path}"


PINS = {
    "arc_validation": Pin("allenai/ai2_arc", ARC_REV, "ARC-Challenge/validation-00000-of-00001.parquet",
                          "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05"),
    "arc_test": Pin("allenai/ai2_arc", ARC_REV, "ARC-Challenge/test-00000-of-00001.parquet",
                    "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"),
    "yesno_train": Pin("ChilleD/StrategyQA", SQA_REV, "data/train-00000-of-00001-506370352f622815.parquet",
                       "82262246f9f669cc69128c64d96e81860d232482565ecb9d9c63e7ee2c6574a7"),
    "yesno_test": Pin("ChilleD/StrategyQA", SQA_REV, "data/test-00000-of-00001-bae602f3ee37f4ca.parquet",
                      "d45b64bac89eea93147731ba4d757459e2d1cb8d7e6e73c59c6501e4e0a0dc61"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified(data, expected, name):
    actual = sha(data)
    if actual != expected:
        raise ValueError(f"{name}: expected SHA-256 {expected}, found {actual}")
    return data


def source_bytes(pin, saved, cache, offline):
    snapshot = cache / ("datasets--" + pin.repo.replace("/", "--")) / "snapshots"
    for path in (saved, snapshot / pin.revision / pin.path):
        if path.exists() or path.is_symlink():
            return verified(path.read_bytes(), pin.sha256, path)
    if offline:
        raise FileNotFoundError(f"offline: missing {pin.url}")
    with urlopen(pin.url, timeout=30) as reply:
        return verified(reply.read(), pin.sha256, pin.url)


def text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected nonempty text, got {value!r}")
    return value


def stem(row):
    question, task = text(row["question"]), row["task"]
    if task in ("arc", "arc2", "arc4", "arcyn"):
        marker = "\n\nProposed answer: " if task == "arcyn" else "\n\nA. "
        question, sep, _ = question.rpartition(marker)
        if not sep:
            raise ValueError(f"{row['qid']}: missing {task} option block")
    return " ".join(unicodedata.normalize("NFKC", text(question)).casefold().split())


def arc_rows(raw, split):
    rows = []
    for r in raw:
        labels, options = r["choices"]["label"], r["choices"]["text"]
        if len(labels) != len(options):
            raise ValueError(f"{r['id']}: unequal option/label counts")
        if len(labels) != 4:
            continue
        if set(labels) not in (set("ABCD"), set("1234")) or r["answerKey"] not in labels:
            raise ValueError(f"{r['id']}: invalid four-choice labels or answer key")
        block = "\n".join(f"{letter}. {text(option)}" for letter, option in zip("ABCD", options))
        rows.append({"qid": f"arc-{split}-{text(r['id'])}", "task": "arc",
                     "question": text(r["question"]) + "\n\n" + block,
                     "gold": "ABCD"[labels.index(r["answerKey"])]})
    return rows


def yesno_rows(raw):
    rows = []
    for r in raw:
        if not isinstance(r["answer"], bool):
            raise ValueError(f"{r['qid']}: expected a boolean StrategyQA answer")
        rows.append({"qid": "sqa-" + text(r["qid"]), "task": "yesno",
                     "question": text(r["question"]), "gold": "yes" if r["answer"] else "no"})
    return rows


def unique_stems(rows):
    if len({r["qid"] for r in rows}) != len(rows):
        raise ValueError("duplicate source qid")
    kept = {}
    for r in sorted(rows, key=lambda r: r["qid"]):
        key = stem(r)
        if key in kept and r["task"] == "yesno" and r["gold"] != kept[key]["gold"]:
            raise ValueError(f"{r['qid']}: conflicting StrategyQA labels for one stem")
        kept.setdefault(key, r)
    return list(kept.values())


def draw(rows, n):
    if len(rows) < n:
        raise ValueError(f"cannot draw {n} distinct items from {len(rows)}")
    order = np.random.Generator(np.random.PCG64(0)).permutation(len(rows))
    return [rows[i] for i in order[:n]]


def cohorts(raw, gsm, dev=DEV, test=TEST):
    arc = {s: arc_rows(raw[f"arc_{s}"], s) for s in ("validation", "test")}
    val, official_test = (unique_stems(arc[s]) for s in ("validation", "test"))
    test_stems = set(map(stem, official_test))
    eligible_val = [r for r in val if stem(r) not in test_stems]
    parts = {s: yesno_rows(raw[f"yesno_{s}"]) for s in ("train", "test")}
    combined = unique_stems(parts["train"] + parts["test"])
    sample = draw(combined, test + dev)
    if len(gsm) != 1319 or len({r["qid"] for r in gsm}) != 1319:
        raise ValueError("expected 1,319 unique E0 GSM8K test IDs")
    chosen = {"arc_test": draw(official_test, test), "arc_dev": draw(eligible_val, dev),
              "yesno_test": sample[:test], "yesno_dev": sample[test:],
              "gsm8k_subset": draw(gsm, test)}
    split_stats = {
        "arc_four_option_rows": {s: len(rows) for s, rows in arc.items()},
        "arc_within_partition_duplicate_stems_removed": {
            "validation": len(arc["validation"]) - len(val), "test": len(arc["test"]) - len(official_test)},
        "arc_validation_stems_excluded_by_official_test": len(val) - len(eligible_val),
        "yesno_combined_unique_stems": len(combined),
        "yesno_within_or_across_partition_duplicates_removed": sum(map(len, parts.values())) - len(combined),
    }
    origins = {r["qid"]: s for s, rows in parts.items() for r in rows}
    split_stats["yesno_selected_by_published_partition"] = {
        split: dict(Counter(origins[r["qid"]] for r in chosen["yesno_" + split]))
        for split in ("dev", "test")}
    return chosen, split_stats


def jsonl_bytes(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def read_lines(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def overlap(selected, historical, task):
    family = "arc" if task in ("arc2", "arc4", "arcyn") else task
    keys = set(map(stem, historical))
    matches = {}
    for split, rows in selected.items():
        if split.startswith(family + "_"):
            ids = [r["qid"] for r in rows if stem(r) in keys]
            rec = {"count": len(ids), "e1_qids": ids}
            if not split.endswith("_dev"):
                rec["count_first_250"] = sum(stem(r) in keys for r in rows[:FALLBACK])
            matches[split] = rec
    return {"rows": len(historical), "unique_stems": len(keys), "overlap": matches}


def historical_audit(root, selected):
    """Audit named dataset pools separately from smaller saved question selections."""
    audit, pools = {}, {}

    def inspect(name, task):
        path = root / name
        if not path.is_file():
            audit[name] = {"status": "unavailable"}
            return
        data = path.read_bytes()
        rows = read_lines(data)
        if not rows or any(r["task"] != task for r in rows):
            raise ValueError(f"{name}: missing or wrong-task prior cohort")
        audit[name] = {"sha256": sha(data), **overlap(selected, rows, task)}
        if name.startswith("data/"):
            pools[name] = rows

    for folder in ("data", "data/review_v1", "data/arc_formats_v1"):
        tasks = ("arc2", "arc4", "arcyn") if folder.endswith("arc_formats_v1") else ("arc", "yesno", "gsm8k")
        for task in tasks:
            splits = ("train", "calib", "dev", "eval", "test") if task == "gsm8k" else ("train", "eval")
            for split in splits:
                inspect(f"{folder}/{task}_{split}.jsonl", task)

    for model_dir in ["runs/local_baseline_v1", *[
        "runs/reader_dev_v1/Qwen2.5-" + size + "-Instruct" for size in ("0.5B", "1.5B", "3B")]]:
        for task in ("arc", "yesno", "gsm8k"):
            inspect(f"{model_dir}/{task}/questions.jsonl", task)

    for name in ("agreement_sweep_v1", "arc_formats_v1_ginkgo", "e5_arc4_7b_v1"):
        path = f"runs/{name}/plan.json"
        if not (root / path).is_file():
            audit[path] = {"status": "unavailable"}
            continue
        data = (root / path).read_bytes()
        plan = json.loads(data)
        record = {"sha256": sha(data), "tasks": {}}
        for task, ids in plan["qids"].items():
            if task not in ("arc", "arc2", "arc4", "arcyn", "yesno", "gsm8k"):
                continue
            src = f"{plan['config']['data']}/{task}_{plan['config']['split']}.jsonl"
            if src not in pools:
                record["tasks"][task] = {"pool": src, "status": "pool unavailable"}
                continue
            if audit[src]["sha256"] != plan["eval_sha256"][task]:
                raise ValueError(f"{path}: prior pool checksum mismatch: {src}")
            by_id = {r["qid"]: r for r in pools[src]}
            if len(by_id) != len(pools[src]) or len(set(ids)) != len(ids):
                raise ValueError(f"{path}: ambiguous cohort IDs: {task}")
            record["tasks"][task] = {"pool": src, **overlap(selected, [by_id[i] for i in ids], task)}
        audit[path] = record
    return audit


def publish(out, files):
    """Preflight every existing file. Install missing files atomically, MANIFEST last."""
    missing = {}
    for name, data in files.items():
        path = out / name
        if path.exists() or path.is_symlink():
            verified(path.read_bytes(), sha(data), path)
        else:
            missing[path] = data
    for path, data in missing.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            tmp.write(data)
            tmp.flush()
            try:
                os.link(tmp.name, path)
            except FileExistsError:  # A concurrent identical prepare is harmless.
                verified(path.read_bytes(), sha(data), path)


def prepare(out, offline=False):
    import pyarrow.parquet as pq

    cache = Path(os.environ.get("HF_HUB_CACHE") or
                 Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")
    files, raw, sources = {}, {}, {}
    for name, pin in PINS.items():
        local = f"sources/{name}.parquet"
        data = source_bytes(pin, out / local, cache, offline)
        files[local] = data
        raw[name] = pq.read_table(io.BytesIO(data), use_threads=False).to_pylist()
        sources[name] = {**asdict(pin), "url": pin.url, "saved": local, "rows": len(raw[name])}
    gsm = read_lines(verified((ROOT / GSM_FILE).read_bytes(), GSM_SHA, GSM_FILE))
    sources["gsm8k"] = {"path": GSM_FILE, "sha256": GSM_SHA, "rows": len(gsm)}
    selected, stats = cohorts(raw, gsm)
    summaries = {}
    for split, rows in selected.items():
        file_rows = [{"qid": r["qid"]} for r in rows] if split == "gsm8k_subset" else rows
        files[f"{split}.jsonl"] = jsonl_bytes(file_rows)
        info = {"rows": len(rows)}
        if split != "gsm8k_subset":
            info["gold_counts"] = dict(Counter(r["gold"] for r in rows))
        if not split.endswith("_dev"):
            info["first_250_sha256"] = sha(jsonl_bytes(file_rows[:FALLBACK]))
            if split != "gsm8k_subset":
                info["first_250_gold_counts"] = dict(Counter(r["gold"] for r in rows[:FALLBACK]))
        summaries[split] = info
    provenance = {
        "version": "e1_v1", "sources": sources, "seed": 0, "source_filter_counts": stats,
        "selection": [
            "Stems exclude rendered ARC options/proposed answers. Apply Unicode NFKC, casefold, "
            "collapse whitespace; preserve punctuation. This detects normalized exact matches, not paraphrases.",
            "ARC and StrategyQA: sort eligible rows by qid, keep the first row per stem without "
            "combining answer keys. Reject conflicts in StrategyQA yes/no labels.",
            "ARC: exactly four options in original order, displayed as A-D. Exclude from validation "
            "every stem in the four-option official test pool. Draw validation and test independently.",
            "StrategyQA: the two published mirror partitions together form the labeled pool; draw "
            "300 test then 200 dev from a single permutation. Neither mirror partition is an E1 training split.",
            "Each draw resets NumPy PCG64(0), permutes row indices, and retains draw order. "
            "GSM8K uses the frozen E0 file order. The 250 fallback is the first 250 test rows/IDs.",
        ],
        "cohorts": summaries,
        "prior_coverage": (
            "Per-file stem matches: original/reviewed native data pools, matched ARC format pools, "
            "saved local baseline and reader-dev question lists, E3/E4/E5 sweep plans joined to their "
            "hash-checked eval pools. Entries overlap and must not be added. Pool or plan membership "
            "is not proof a model trained on a question. No per-update training exposure, paraphrase "
            "search, or base-model pretraining audit. No generations or prior model scores used in selection."
        ),
        "prior_cohorts": historical_audit(ROOT, selected),
    }
    files["provenance.json"] = (json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode()
    files["MANIFEST"] = "".join(f"{sha(files[name])}  {name}\n" for name in sorted(files)
                                if not name.startswith("sources/")).encode()
    publish(out, files)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/e1_v1")
    parser.add_argument("--offline", action="store_true", help="never download missing public pins")
    args = parser.parse_args()
    print(json.dumps(prepare(args.out, args.offline), indent=2))


if __name__ == "__main__":
    main()
