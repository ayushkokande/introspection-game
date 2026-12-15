"""Question identity checks shared by preparation, training and reporting."""
from __future__ import annotations

import json
from pathlib import Path


def question_key(row: dict) -> str:
    return " ".join(row["question"].split())


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def validate_unique(rows: list[dict], name: str, questions: bool = True) -> None:
    if not rows:
        raise ValueError(f"{name}: empty dataset")
    for field, values in [("qid", [r["qid"] for r in rows])] + (
        [("question", [question_key(r) for r in rows])] if questions else []
    ):
        if len(set(values)) != len(values):
            raise ValueError(f"{name}: duplicate {field}; split by unique questions before use")


def validate_disjoint(train: list[dict], heldout: list[dict], name: str) -> None:
    validate_unique(train, name + " train")
    validate_unique(heldout, name + " heldout")
    ids = {r["qid"] for r in train} & {r["qid"] for r in heldout}
    texts = {question_key(r) for r in train} & {question_key(r) for r in heldout}
    if ids or texts:
        raise ValueError(f"{name}: train/heldout overlap ({len(ids)} IDs, {len(texts)} questions)")


def deduplicate_exact(rows: list[dict]) -> list[dict]:
    """Keep the first copy of an identical question; conflicting golds are an error."""
    kept = {}
    for row in rows:
        key = question_key(row)
        if key in kept and kept[key]["gold"] != row["gold"]:
            raise ValueError(f"conflicting gold for {row['qid']}")
        kept.setdefault(key, row)
    return list(kept.values())


def deduplicate_trivia(rows: list[dict], drop_conflicting_ids: bool = False) -> list[dict]:
    """Merge repeated questions and aliases, deterministically, before splitting.

    Identical text under different IDs is also merged. A reused ID with conflicting
    question text is rejected, or all rows for that ID are explicitly excluded.
    """
    ids: dict[str, str] = {}
    conflicts = set()
    for row in rows:
        key = question_key(row)
        if row["qid"] in ids and ids[row["qid"]] != key:
            conflicts.add(row["qid"])
        ids[row["qid"]] = key
    if conflicts and not drop_conflicting_ids:
        raise ValueError(f"conflicting question text for {sorted(conflicts)}")
    merged: dict[str, dict] = {}
    for row in sorted(rows, key=lambda r: r["qid"]):
        if row["qid"] in conflicts:
            continue
        key = question_key(row)
        if key not in merged:
            merged[key] = {**row, "gold": set(row["gold"])}
        else:
            merged[key]["gold"].update(row["gold"])
    result = [{**r, "gold": sorted(r["gold"])} for r in merged.values()]
    result.sort(key=lambda r: r["qid"])
    validate_unique(result, "deduplicated trivia")
    return result
