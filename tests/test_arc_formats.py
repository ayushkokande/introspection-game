import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from prepare_arc_formats import build, parse  # noqa: E402

from introspect.tasks import ARC_FORMATS, INSTRUCTIONS, TASKS, gold_keys, is_correct, read_key  # noqa: E402


def _rows(n: int) -> list[dict]:
    rows = []
    for i in range(n):
        gold = "ABCD"[i % 4]
        opts = "\n".join(f"{k}. opt{i}{k}" for k in "ABCD")
        rows.append({"qid": f"arc-test-q{i}", "question": f"Stem {i}?\n\n{opts}", "gold": gold, "task": "arc"})
    rows.append({"qid": "arc-test-three", "question": "Three?\n\nA. x\nB. y\nC. z", "gold": "A", "task": "arc"})
    return rows


@pytest.fixture(scope="module")
def built():
    return build(_rows(41), seed=0)


def test_same_questions_in_every_format(built):
    sources = [[r["source_qid"] for r in built[f]] for f in ARC_FORMATS]
    assert sources[0] == sources[1] == sources[2]
    assert len(sources[0]) == 41  # the three-option question is dropped
    assert all(r["task"] == f for f in ARC_FORMATS for r in built[f])


def test_arc2_holds_gold_and_one_wrong_option_balanced(built):
    golds = [r["gold"] for r in built["arc2"]]
    assert golds.count("A") == 20 and golds.count("B") == 21
    for a2, a4 in zip(built["arc2"], built["arc4"]):
        _, o4 = parse(a4)
        _, o2 = parse(a2)
        assert set(o2) == {"A", "B"}
        assert o2[a2["gold"]] == o4[a4["gold"]]
        wrong = "B" if a2["gold"] == "A" else "A"
        assert o2[wrong] == o4[a2["distractor"]] and a2["distractor"] != a4["gold"]


def test_arcyn_shows_gold_or_the_arc2_distractor_balanced(built):
    golds = [r["gold"] for r in built["arcyn"]]
    assert golds.count("yes") == 20 and golds.count("no") == 21
    for yn, a4 in zip(built["arcyn"], built["arc4"]):
        _, o4 = parse(a4)
        shown = yn["question"].split("Proposed answer: ")[1].split("\n\n")[0]
        assert shown == o4[a4["gold"] if yn["gold"] == "yes" else yn["distractor"]]
        assert "\nA. " not in yn["question"]


def test_deterministic(built):
    assert build(_rows(41), seed=0) == built
    assert build(_rows(41), seed=1) != built


def test_readers_and_instructions():
    assert set(TASKS).isdisjoint(ARC_FORMATS)
    assert INSTRUCTIONS["arc2"] == INSTRUCTIONS["arc4"] == INSTRUCTIONS["arc"]
    assert INSTRUCTIONS["arcyn"] == INSTRUCTIONS["yesno"]
    assert read_key("so \\boxed{B}", "arc2") == "B"
    assert read_key("\\boxed{(c)}", "arc4") == "C"
    assert read_key("\\boxed{No}", "arcyn") == "no"
    assert is_correct(read_key("\\boxed{yes}", "arcyn"), gold_keys({"task": "arcyn", "gold": "yes"}))
