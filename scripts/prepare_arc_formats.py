"""Write the same ARC-Challenge questions in three formats: 4 choices, 2 choices, and yes/no.

Source: ``arc_train.jsonl`` / ``arc_eval.jsonl`` from ``prepare_tasks.py``. Only questions with exactly four options
are kept, so every format holds the same questions (same ``qid`` stem).

    arc4    the original question and its four options, unchanged (gold position as in ARC)
    arc2    the gold option and one wrong option drawn at random; the gold is option A for exactly half of the
            questions (rounded down) and B for the rest, so answering one letter always scores 50% (+-0.5 question)
    arcyn   the question stem and one proposed answer: the gold option for exactly half of the questions (answer
            "yes"), otherwise the same wrong option as in arc2 (answer "no"). No other options are shown.

So the information shown shrinks from arc4 to arc2 to arcyn: arcyn's proposed answer is one of arc2's two options.
Each row keeps ``source_gold`` (the arc4 letter) and ``distractor`` (the arc4 letter of the wrong option used).

Usage: PYTHONPATH=src python scripts/prepare_arc_formats.py [--src data/review_v1] [--out data/arc_formats_v1]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEED = 0
FORMATS = ("arc4", "arc2", "arcyn")


def parse(item: dict) -> tuple[str, dict[str, str]]:
    stem, block = item["question"].rsplit("\n\n", 1)
    options = {}
    for line in block.split("\n"):
        letter, text = line[0], line[3:]
        assert line[1:3] == ". ", line
        options[letter] = text
    return stem, options


def balanced(n: int, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask with exactly n // 2 True values at random positions."""
    mask = np.zeros(n, dtype=bool)
    mask[rng.permutation(n)[: n // 2]] = True
    return mask


def build(rows: list[dict], seed: int) -> dict[str, list[dict]]:
    parsed = [(r, *parse(r)) for r in rows]
    parsed = [(r, stem, opts) for r, stem, opts in parsed if len(opts) == 4]
    n = len(parsed)
    rng_d, rng_pos, rng_yn = (np.random.default_rng([seed, k]) for k in range(3))
    gold_first = balanced(n, rng_pos)
    show_gold = balanced(n, rng_yn)
    out: dict[str, list[dict]] = {f: [] for f in FORMATS}
    for i, (r, stem, opts) in enumerate(parsed):
        gold = r["gold"]
        wrong = sorted(k for k in opts if k != gold)
        distractor = wrong[int(rng_d.integers(len(wrong)))]
        base = {"source_qid": r["qid"], "source_gold": gold, "distractor": distractor}
        out["arc4"].append({"qid": r["qid"].replace("arc-", "arc4-", 1), "question": r["question"], "gold": gold,
                            "task": "arc4", **base})
        pair = [opts[gold], opts[distractor]] if gold_first[i] else [opts[distractor], opts[gold]]
        out["arc2"].append({"qid": r["qid"].replace("arc-", "arc2-", 1),
                            "question": f"{stem}\n\nA. {pair[0]}\nB. {pair[1]}",
                            "gold": "A" if gold_first[i] else "B", "task": "arc2", **base})
        shown = opts[gold] if show_gold[i] else opts[distractor]
        out["arcyn"].append({"qid": r["qid"].replace("arc-", "arcyn-", 1),
                             "question": f"{stem}\n\nProposed answer: {shown}\n\nIs the proposed answer correct?",
                             "gold": "yes" if show_gold[i] else "no", "task": "arcyn", **base})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="data/review_v1")
    ap.add_argument("--out", default="data/arc_formats_v1")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for split, seed in (("train", SEED), ("eval", SEED + 1)):
        rows = [json.loads(line) for line in (src / f"arc_{split}.jsonl").open()]
        for fmt, items in build(rows, seed).items():
            name = f"{fmt}_{split}.jsonl"
            with (out / name).open("w") as f:
                for it in items:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
            print(f"{out / name}: {len(items)} questions")
            names.append(name)
    lines = [f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}" for n in names]
    (out / "MANIFEST").write_text("\n".join(lines) + "\n")
    src_hashes = {f"arc_{s}.jsonl": hashlib.sha256((src / f"arc_{s}.jsonl").read_bytes()).hexdigest()
                  for s in ("train", "eval")}
    (out / "provenance.json").write_text(json.dumps(
        {"script": "scripts/prepare_arc_formats.py", "seeds": {"train": SEED, "eval": SEED + 1},
         "source": str(src), "source_sha256": src_hashes}, indent=2) + "\n")


if __name__ == "__main__":
    main()
