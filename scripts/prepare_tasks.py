"""Download ARC-Challenge, StrategyQA and TriviaQA and write train / eval splits to ``data/``.

GSM8K comes from ``prepare_data.py`` (``gsm8k_train`` for training; 300 questions of ``gsm8k_test`` for evaluation).

    arc_train / arc_eval        ARC-Challenge train (1,119) / 300 of test (1,172)
    yesno_train / yesno_eval    StrategyQA train (1,603) / 300 of test (687)
    trivia_train / trivia_eval  TriviaQA rc.nocontext validation (17,944) split: 300 for eval, the rest for training
                                (the test split has no answers)
    gsm8k_eval                  300 of gsm8k_test
    math_train / math_eval      MATH train problems not in MATH-500 / 300 of MATH-500
    knk_train / knk_eval        Knights and Knaves, 3 to 5 people: train (3,000) / 300 of test (100 per size)

Each line: ``{"qid", "question", "gold", "task"}``; ``gold`` is a letter (arc), "yes"/"no" (yesno), a list of
aliases (trivia), the GSM8K solution text (gsm8k), the MATH answer (math), or the knights as a sorted comma-joined
lower-case list, "none" if there are none (knk).

Usage: PYTHONPATH=src:scripts python scripts/prepare_tasks.py [--out data]
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from introspect.integrity import deduplicate_exact, deduplicate_trivia, validate_disjoint

EVAL_SIZE = 300
SEED = 0


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} questions")


def pick(rows: list[dict], n: int) -> list[dict]:
    idx = sorted(np.random.default_rng(SEED).permutation(len(rows))[:n])
    return [rows[i] for i in idx]


def arc(split: str) -> list[dict]:
    path = hf_hub_download("allenai/ai2_arc", f"ARC-Challenge/{split}-00000-of-00001.parquet", repo_type="dataset")
    rows = []
    for _, r in pd.read_parquet(path).iterrows():
        labels, texts = list(r["choices"]["label"]), list(r["choices"]["text"])
        letters = "ABCDE"[: len(labels)]
        if r["answerKey"] not in labels:
            continue
        gold = letters[labels.index(r["answerKey"])]
        options = "\n".join(f"{letter}. {text}" for letter, text in zip(letters, texts))
        rows.append({"qid": f"arc-{split}-{r['id']}", "question": f"{r['question']}\n\n{options}", "gold": gold,
                     "task": "arc"})
    return rows


def strategyqa(split: str) -> list[dict]:
    files = {"train": "data/train-00000-of-00001-506370352f622815.parquet",
             "test": "data/test-00000-of-00001-bae602f3ee37f4ca.parquet"}
    path = hf_hub_download("ChilleD/StrategyQA", files[split], repo_type="dataset")
    return [{"qid": f"sqa-{r['qid']}", "question": r["question"],
             "gold": "yes" if str(r["answer"]).lower() == "true" else "no", "task": "yesno"}
            for _, r in pd.read_parquet(path).iterrows()]


def trivia() -> list[dict]:
    path = hf_hub_download("mandarjoshi/trivia_qa", "rc.nocontext/validation-00000-of-00001.parquet",
                           repo_type="dataset")
    frame = pd.read_parquet(path, columns=["question", "question_id", "answer"])
    return [{"qid": f"trivia-{r['question_id']}", "question": r["question"],
             "gold": sorted(set(r["answer"]["aliases"]) | {r["answer"]["value"]}), "task": "trivia"}
            for _, r in frame.iterrows()]


def knights_and_knaves(split: str) -> list[dict]:
    rows = []
    for people in (3, 4, 5):
        name = f"{split}/people{people}_num{1000 if split == 'train' else 100}.jsonl"
        path = hf_hub_download("K-and-K/knights-and-knaves", name, repo_type="dataset")
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                names = ast.literal_eval(r["names"]) if isinstance(r["names"], str) else list(r["names"])
                sol = ast.literal_eval(r["solution"]) if isinstance(r["solution"], str) else list(r["solution"])
                knights = sorted(n.lower() for n, is_knight in zip(names, sol) if is_knight)
                rows.append({"qid": f"knk-{split}-{people}-{r['index']}", "question": r["quiz"],
                             "gold": ",".join(knights) or "none", "task": "knk", "people": people})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data")
    args = parser.parse_args()
    out = Path(args.out)

    write_jsonl(out / "arc_train.jsonl", deduplicate_exact(arc("train")))
    write_jsonl(out / "arc_eval.jsonl", pick(arc("test"), EVAL_SIZE))
    write_jsonl(out / "yesno_train.jsonl", strategyqa("train"))
    write_jsonl(out / "yesno_eval.jsonl", pick(strategyqa("test"), EVAL_SIZE))
    rows = deduplicate_trivia(trivia(), drop_conflicting_ids=True)
    order = np.random.default_rng(SEED).permutation(len(rows))
    eval_rows = [rows[i] for i in sorted(order[:EVAL_SIZE])]
    train_rows = [rows[i] for i in sorted(order[EVAL_SIZE:])]
    validate_disjoint(train_rows, eval_rows, "trivia")
    write_jsonl(out / "trivia_eval.jsonl", eval_rows)
    write_jsonl(out / "trivia_train.jsonl", train_rows)
    from prepare_data import math500, math_train

    test_problems = {r["question"].strip() for r in math500()}
    write_jsonl(out / "math_train.jsonl", deduplicate_exact([r for r in math_train() if r["question"].strip() not in test_problems]))
    write_jsonl(out / "math_eval.jsonl", pick(math500(), EVAL_SIZE))
    write_jsonl(out / "knk_train.jsonl", knights_and_knaves("train"))
    write_jsonl(out / "knk_eval.jsonl", pick(knights_and_knaves("test"), EVAL_SIZE))
    with (out / "gsm8k_test.jsonl").open() as f:
        gsm = [json.loads(line) for line in f]
    write_jsonl(out / "gsm8k_eval.jsonl", pick(gsm, EVAL_SIZE))

    names = ["arc_train", "arc_eval", "yesno_train", "yesno_eval", "trivia_train", "trivia_eval", "gsm8k_eval",
             "math_train", "math_eval", "knk_train", "knk_eval"]
    lines = [f"{hashlib.sha256((out / f'{n}.jsonl').read_bytes()).hexdigest()}  {n}.jsonl" for n in names]
    (out / "MANIFEST_tasks").write_text("\n".join(lines) + "\n")
    print(f"{out / 'MANIFEST_tasks'}: checksums of {len(lines)} files")


if __name__ == "__main__":
    main()
