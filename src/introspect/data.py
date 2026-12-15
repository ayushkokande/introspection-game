"""Question sets used by the experiments.

``scripts/prepare_data.py`` writes one JSONL file per split into ``data/``.
Each line is ``{"qid", "question", "gold", "task"}``.

Splits:
    gsm8k_test   GSM8K test set (1,319 questions)
    math500      MATH-500 (500 questions)
    gsm8k_calib  500 GSM8K train questions held out for calibration; never trained on
    gsm8k_dev    200 other GSM8K train questions, for debugging the prompt and extractor
    gsm8k_train  the remaining GSM8K train questions
    math_dev     200 MATH train problems (none are in MATH-500), for debugging the
                 prompt, the token limit and the MATH answer reader

``data/MANIFEST`` records a SHA-256 checksum for each file.
"""

from __future__ import annotations

import json
from pathlib import Path

SPLIT_TASK = {
    "gsm8k_test": "gsm8k",
    "gsm8k_calib": "gsm8k",
    "gsm8k_dev": "gsm8k",
    "gsm8k_train": "gsm8k",
    "math500": "math",
    "math_dev": "math",
}

CALIB_SIZE = 500
DEV_SIZE = 200
SPLIT_SEED = 0


def load_split(name: str, data_dir: str | Path = "data", limit: int | None = None) -> list[dict]:
    if name not in SPLIT_TASK:
        raise ValueError(f"unknown split {name!r}; expected one of {sorted(SPLIT_TASK)}")
    path = Path(data_dir) / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/prepare_data.py first")
    with path.open() as f:
        items = [json.loads(line) for line in f]
    return items[:limit] if limit else items
