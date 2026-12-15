"""Reproduce E0 GSM8K metrics for E1's full and size-matched cohorts without generating answers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from e1_jobs import PINS
from introspect.metrics import auroc, bootstrap_ci


def select(arrays, ids, n_full=1319):
    qids = arrays["qids"].tolist()
    if len(qids) != n_full or len(set(qids)) != n_full:
        raise ValueError(f"expected all {n_full} unique E0 questions")
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(qids):
        raise ValueError("the reference selection contains missing or duplicated IDs")
    pos = {qid: i for i, qid in enumerate(qids)}
    ix = [pos[q] for q in ids]
    top, correct, expected, greedy = (np.asarray(arrays[k]) for k in
                                       ("top_count", "maj_correct", "maj_expected", "greedy_correct"))
    if (top.shape != (5, n_full) or correct.shape != top.shape or expected.shape != top.shape
            or greedy.shape != (n_full,)):
        raise ValueError("incomplete E0 seed/question arrays")
    if (not np.isin(top, np.arange(9)).all() or not np.isin(correct, [0, 1]).all()
            or not np.isin(greedy, [0, 1]).all() or not ((expected >= 0) & (expected <= 1)).all()):
        raise ValueError("invalid E0 counts or labels")
    return top[:, ix], correct[:, ix].astype(bool), expected[:, ix], greedy[ix]


def summarize(arrays, ids, n_boot=2000):
    top, labels, expected, greedy = select(arrays, ids)

    def per_seed(ix):
        return np.array([auroc(count[ix], y[ix]) for count, y in zip(top, labels)])

    values = per_seed(np.arange(len(ids)))
    if not np.isfinite(values).all():
        raise ValueError("AUROC undefined in a reference seed")
    return {"n_questions": len(ids), "seeds": [0, 1, 2, 3, 4], "greedy_accuracy": float(greedy.mean()),
            "majority_expected_by_seed": expected.mean(axis=1).tolist(), "auroc_by_seed": values.tolist(),
            "auroc_mean": float(values.mean()), "auroc_sd": float(values.std(ddof=1)),
            "auroc_question_ci": bootstrap_ci(lambda ix: per_seed(ix).mean(), len(ids), n_boot, 0)}


def read_ids(path):
    # Accept a JSON array, or JSONL with one item (qid string or question object) per line.
    text = path.read_text().strip()
    rows = json.loads(text) if text.startswith("[") else [json.loads(line) for line in text.splitlines()]
    return [r if isinstance(r, str) else r["qid"] for r in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e0", type=Path, default=Path("runs/step0_v2"))
    p.add_argument("--full", type=Path, default=Path("data/gsm8k_test.jsonl"))
    p.add_argument("--subset", required=True, type=Path, help="frozen size-matched E1 reference IDs")
    p.add_argument("--n-test", type=int, choices=(250, 300), default=300)
    args = p.parse_args()
    all_ids, subset = read_ids(args.full), read_ids(args.subset)[:args.n_test]
    if len(all_ids) != 1319 or len(subset) != args.n_test:
        p.error("wrong full or size-matched selection count")
    files = {m: args.e0 / m.split("/")[-1] / "gsm8k_test.per_question.npz" for m in json.loads(PINS.read_text())}
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        p.error("original E0 arrays not found (do not substitute E3):\n" + "\n".join(missing))
    result = {}
    for model, path in files.items():
        with np.load(path, allow_pickle=False) as arrays:
            result[model] = {"full": summarize(arrays, all_ids), "matched": summarize(arrays, subset)}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
