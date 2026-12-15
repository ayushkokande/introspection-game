"""Download GSM8K and MATH-500 and write the question splits to ``data/``.

Usage: python scripts/prepare_data.py [--out data]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from introspect.answers import extract_boxed
from introspect.data import CALIB_SIZE, DEV_SIZE, SPLIT_SEED

MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus"]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} questions")


def gsm8k(split: str) -> list[dict]:
    path = hf_hub_download("openai/gsm8k", f"main/{split}-00000-of-00001.parquet",
                           repo_type="dataset")
    frame = pd.read_parquet(path)
    return [{"qid": f"gsm8k-{split}-{i}", "question": q, "gold": a, "task": "gsm8k"}
            for i, (q, a) in enumerate(zip(frame["question"], frame["answer"]))]


def math500() -> list[dict]:
    path = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset")
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    return [{"qid": f"math500-{r['unique_id']}", "question": r["problem"], "gold": r["answer"],
             "task": "math", "level": r["level"], "subject": r["subject"]} for r in rows]


def math_train() -> list[dict]:
    """MATH train problems; the gold answer is the last boxed answer of the solution."""
    rows = []
    for subject in MATH_SUBJECTS:
        path = hf_hub_download("EleutherAI/hendrycks_math", f"{subject}/train-00000-of-00001.parquet",
                               repo_type="dataset")
        frame = pd.read_parquet(path)
        for i, row in frame.iterrows():
            gold = extract_boxed(row["solution"])
            if gold:
                rows.append({"qid": f"math-train-{subject}-{i}", "question": row["problem"],
                             "gold": gold, "task": "math", "level": row["level"],
                             "subject": subject})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    write_jsonl(out / "gsm8k_test.jsonl", gsm8k("test"))
    write_jsonl(out / "math500.jsonl", math500())

    train = gsm8k("train")
    order = np.random.default_rng(SPLIT_SEED).permutation(len(train))
    calib = sorted(order[:CALIB_SIZE])
    dev = sorted(order[CALIB_SIZE : CALIB_SIZE + DEV_SIZE])
    rest = sorted(order[CALIB_SIZE + DEV_SIZE :])
    write_jsonl(out / "gsm8k_calib.jsonl", [train[i] for i in calib])
    write_jsonl(out / "gsm8k_dev.jsonl", [train[i] for i in dev])
    write_jsonl(out / "gsm8k_train.jsonl", [train[i] for i in rest])

    math_rows = math_train()
    test_problems = {r["question"].strip() for r in math500()}
    math_rows = [r for r in math_rows if r["question"].strip() not in test_problems]
    pick = sorted(np.random.default_rng(SPLIT_SEED).permutation(len(math_rows))[:DEV_SIZE])
    write_jsonl(out / "math_dev.jsonl", [math_rows[i] for i in pick])

    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
             for p in sorted(out.glob("*.jsonl"))]
    (out / "MANIFEST").write_text("\n".join(lines) + "\n")
    print(f"{out / 'MANIFEST'}: checksums of {len(lines)} files")


if __name__ == "__main__":
    main()
