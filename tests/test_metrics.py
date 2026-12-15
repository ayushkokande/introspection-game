import math

import numpy as np
import pytest

from introspect.metrics import (auroc, bootstrap_ci, group_stats, measured_gate,
                                reliability_curve, signals_differ)


def rng():
    return np.random.default_rng(0)


def test_group_stats_clear_majority():
    stats = group_stats(["29"] * 5 + ["31"] * 2 + ["36"], rng(), gold="31")
    assert stats["majority"] == "29" and stats["top_count"] == 5 and not stats["tie"]
    assert stats["n_distinct"] == 3 and stats["n_invalid"] == 0
    assert stats["n_correct"] == 2 and stats["n_distinct_wrong"] == 2
    assert stats["top_wrong_count"] == 5 and stats["majority_expected"] == 0.0


def test_group_stats_tie_is_flagged_and_broken_among_winners():
    stats = group_stats(["1", "1", "2", "2", "3", "4", "5", "6"], rng())
    assert stats["tie"] and stats["top_count"] == 2 and stats["n_distinct"] == 6
    assert stats["majority"] in {"1", "2"}
    assert group_stats(["1", "1", "2", "2"], rng(), gold="1")["majority_expected"] == 0.5


def test_group_stats_unreadable_answers_never_agree():
    stats = group_stats([None, None, None, "7", "7", None, None, None], rng())
    assert stats["majority"] == "7" and stats["top_count"] == 2
    assert stats["n_distinct"] == 1 and stats["n_invalid"] == 6
    assert stats["n_distinct_singleton"] == 7
    empty = group_stats([None] * 8, rng())
    assert empty["majority"] is None and empty["top_count"] == 0 and empty["n_invalid"] == 8


def test_auroc_known_values():
    assert auroc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [False, False, True, True]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [False, True, False, True]) == 0.5
    # one positive above both negatives, one tied with a negative: (2 + 1.5) / 4
    assert auroc([3, 2, 2, 1], [True, True, False, False]) == pytest.approx(0.875)


def test_auroc_single_class_is_nan():
    assert math.isnan(auroc([1, 2, 3], [True, True, True]))


def test_auroc_matches_pairwise_definition():
    gen = np.random.default_rng(1)
    scores = gen.integers(0, 9, size=200)
    labels = gen.random(200) < 0.4
    pos, neg = scores[labels], scores[~labels]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    assert auroc(scores, labels) == pytest.approx(wins / (len(pos) * len(neg)))


def test_bootstrap_ci_brackets_the_mean():
    values = np.random.default_rng(2).random(500)
    low, high = bootstrap_ci(lambda i: values[i].mean(), len(values), 500, seed=0)
    assert low < values.mean() < high
    assert high - low < 0.12


def test_reliability_curve_and_gate():
    top = np.array([1] * 30 + [4] * 30 + [8] * 30 + [6] * 3)
    correct = np.array([0] * 30 + [1] * 12 + [0] * 18 + [1] * 30 + [1] * 3)
    curve = reliability_curve(top, correct, 8)
    by_count = {row["top_count"]: row for row in curve}
    assert by_count[1]["accuracy"] == 0.0 and by_count[4]["accuracy"] == pytest.approx(0.4)
    assert by_count[8]["accuracy"] == 1.0 and by_count[2]["n"] == 0
    # count 6 is right every time but has too few groups; the gate is 8
    assert measured_gate(curve, min_groups=20) == 8
    assert measured_gate(curve, min_groups=1) == 6


def test_gate_requires_every_higher_bin_above_half():
    curve = [{"top_count": c, "n": 50, "accuracy": a}
             for c, a in zip(range(1, 9), [0.1, 0.2, 0.6, 0.4, 0.7, 0.8, 0.9, 0.95])]
    assert measured_gate(curve) == 5


def test_signals_differ():
    assert not signals_differ(["A"] * 6 + ["B"] * 2)
    assert not signals_differ(["A"] * 4 + ["B"] * 2 + ["C"] * 2)
    assert signals_differ(["A"] * 4 + ["B"] * 2 + [None] * 2)
    assert signals_differ(["A"] * 5 + ["B"] * 2 + ["C"])
    assert signals_differ(["A"] * 4 + ["B"] * 4)
    assert not signals_differ([None] * 8)
