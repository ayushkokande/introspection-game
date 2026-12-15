import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from e1_gsm_reference import select, summarize
from e1_jobs import budget, passes


def test_frozen_plan():
    dev, test = passes("dev"), passes("test")
    assert len(dev) == len(set(dev)) == 20
    assert len(test) == len(set(test)) == 60
    assert all(re.fullmatch(r"[a-f0-9]{40}", rev) for _, rev, _, _ in test)
    assert len({model for model, _, _, _ in test}) == 5
    assert all(task != "gsm8k" for _, _, task, _ in dev + test)
    assert sum(200 * (1 if name == "greedy" else 8) for _, _, _, name in dev) == 18000
    assert sum(300 * (1 if name == "greedy" else 8) for _, _, _, name in test) == 123000


def test_budget_uses_spent_hours_and_fallback():
    assert budget(4, 1, 3)["test_questions"] == 300
    assert budget(9, 1, 3)["test_questions"] == 250
    assert budget(14, 1, 3)["test_questions"] is None
    assert budget(4, 1, 3, 10)["test_questions"] is None
    assert budget(14, 1, 3, 100)["test_questions"] is None
    for hours in ((1, 2, 1), (2, 1, 0), (float("nan"), 1, 1)):
        with pytest.raises(ValueError):
            budget(*hours)


def test_e0_reference_matches_by_id_not_position():
    ids = np.array([f"q{i}" for i in range(1319)])
    y = np.arange(1319) % 2 == 0
    labels = np.tile(y, (5, 1))
    a = dict(qids=ids, top_count=2 + 5 * labels, maj_correct=labels, maj_expected=labels, greedy_correct=y)
    _, correct, _, greedy = select(a, ["q7", "q12", "q4"])
    assert correct[0].tolist() == greedy.tolist() == [False, True, True]
    assert summarize(a, list(ids[:300]), n_boot=8)["auroc_question_ci"] == (1., 1.)
    with pytest.raises(ValueError, match="missing or duplicated"):
        select(a, ["q0", "q0"])
    with pytest.raises(ValueError, match="incomplete"):
        select(dict(a, top_count=a["top_count"][:4]), ["q0"])
