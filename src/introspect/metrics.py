"""Agreement statistics over groups of sampled answers, AUROC and bootstrap intervals."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
from scipy.stats import rankdata


def group_stats(keys: Sequence[str | None], rng: np.random.Generator,
                gold: str | None = None) -> dict:
    """Summarise one group of sampled answers.

    Unreadable answers (None) never agree with anything. Three counts of distinct
    answers are returned, because they differ when answers are unreadable:
      n_distinct           distinct readable answers (unreadable ones left out)
      n_distinct_singleton unreadable answers counted as distinct answers of their own
      n_readable           number of readable answers
    The majority answer is the most common readable answer; ties are broken at
    random among the tied answers. ``majority_expected`` is the expected
    correctness of that random tie-break (needs ``gold``).
    """
    counts = Counter(k for k in keys if k is not None)
    n = len(keys)
    n_readable = sum(counts.values())
    n_invalid = n - n_readable
    out = {"n_invalid": n_invalid, "n_readable": n_readable, "n_distinct": len(counts),
           "n_distinct_singleton": len(counts) + n_invalid,
           "signals_differ": signals_differ(keys)}
    if gold is not None:
        wrong = Counter({k: c for k, c in counts.items() if k != gold})
        n_wrong = sum(wrong.values())
        out.update(n_correct=counts.get(gold, 0), n_wrong_readable=n_wrong,
                   n_distinct_wrong=len(wrong),
                   top_wrong_count=max(wrong.values()) if wrong else 0)
    if not counts:
        out.update(majority=None, top_count=0, tie=False, majority_expected=0.0)
        return out
    top = max(counts.values())
    winners = sorted(k for k, c in counts.items() if c == top)
    tie = len(winners) > 1
    out.update(majority=winners[int(rng.integers(len(winners)))] if tie else winners[0],
               top_count=top, tie=tie)
    if gold is not None:
        out["majority_expected"] = (gold in winners) / len(winners)
    return out


def signals_differ(keys: Sequence[str | None]) -> bool:
    """Whether vote share and binary majority vote give different GRPO advantages.

    Under vote share a rollout's reward is the count of its answer (0 if unreadable);
    under majority vote it is 1 for the majority answer, else 0. After group
    standardisation the two agree exactly when vote share takes at most two values
    and the top count is held by one answer.
    """
    counts = Counter(k for k in keys if k is not None)
    if not counts:
        return False
    shares = {counts[k] if k is not None else 0 for k in keys}
    top = max(counts.values())
    tie = sum(1 for c in counts.values() if c == top) > 1
    return len(shares) > 2 or tie


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Probability that a positive scores above a negative; ties count one half.

    Returns nan when one of the two classes is empty.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum())
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_ci(stat: Callable[[np.ndarray], float], n: int, n_boot: int, seed: int,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile interval for ``stat(indices)`` when the ``n`` questions are resampled."""
    values = bootstrap_values(stat, n, n_boot, seed)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    tail = (1 - level) / 2 * 100
    return float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail))


def bootstrap_values(stat: Callable[[np.ndarray], float], n: int, n_boot: int,
                     seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([stat(rng.integers(0, n, size=n)) for _ in range(n_boot)], dtype=float)


def reliability_curve(top_counts: np.ndarray, correct: np.ndarray, group_size: int) -> list[dict]:
    """For each top-answer count 1..group_size: number of groups and how often the
    top answer is correct."""
    rows = []
    for count in range(1, group_size + 1):
        mask = top_counts == count
        n = int(mask.sum())
        rows.append({"top_count": count, "n": n,
                     "accuracy": float(correct[mask].mean()) if n else float("nan")})
    return rows


def measured_gate(curve: list[dict], min_groups: int = 20) -> int | None:
    """Smallest top-answer count c such that, in every bin at or above c that has at
    least ``min_groups`` groups, the top answer is correct more often than wrong.
    Bins below ``min_groups`` are ignored; c itself must have enough groups."""
    rows = [r for r in curve if r["n"] >= min_groups]
    for i, row in enumerate(rows):
        if all(r["accuracy"] > 0.5 for r in rows[i:]):
            return row["top_count"]
    return None
