"""CPU-only E1 scoring tests: all rows and labels below are synthetic."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import e1_score as score
from introspect.metrics import auroc


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def row(qid="q", sample=0, key="A", **kwargs):
    return {"qid": qid, "sample": sample,
            "text": "No box" if key is None else rf"The final answer is \boxed{{{key}}}",
            "truncated": False, "n_tokens": 10, **kwargs}


@pytest.mark.parametrize(("task", "text", "key"), [
    ("arc", r"\boxed{a} ... \boxed{\text{(b)}.}", "B"),
    ("arc", r"\boxed{B.}", "B"), ("arc", r"\boxed{b)}", "B"),
    ("yesno", r"\boxed{\text{ YES! }}", "yes"), ("yesno", r"\boxed{“no.”}", "no"),
    ("arc", r"the answer is A", None), ("arc", r"\boxed{A. A good answer}", None),
    ("arc", r"\boxed{(B), (C)}", None), ("arc", r"\boxed{E}", None),
    ("arc", r"\boxed{1}", None), ("yesno", r"\boxed{true}", None),
    ("yesno", r"\boxed{no, because}", None), ("yesno", r"\boxed{y.e.s}", None),
    ("yesno", r"\boxed{yes} ... \boxed{NO", None),
    ("yesno", r"\boxed{yes} ... \boxed{ }", None),
    ("arc", r"\fbox{A}", None), ("arc", r"\boxed{\mathrm{A}}", None),
])
def test_strict_final_box(task, text, key):
    assert score.read_key(text, task) == key


@pytest.mark.parametrize(("records", "why"), [
    ([row()], "missing"), ([row(), row()], "duplicate"),
    ([row(sample=-1)], "sample"), ([row(sample=2)], "sample"),
    ([row(sample=True)], "sample"), ([row("extra")], "unexpected qid"),
    ([row(text=None)], "invalid text"), ([row(truncated=1)], "truncated"),
    ([row(n_tokens=True)], "n_tokens"), ([row(n_tokens=-1)], "n_tokens"),
    ([row(n_tokens=1025)], "n_tokens"), ([{"qid": "q", "sample": 0}], "invalid text"),
])
def test_invalid_pass_rows(tmp_path, records, why):
    path = tmp_path / "pass.jsonl"
    write_rows(path, records)
    with pytest.raises(ValueError, match=why):
        score.load_pass(path, {"q": "A"}, 2)


def test_order_and_torn_tail(tmp_path):
    path = tmp_path / "pass.jsonl"
    rows = [row("q1", 1), row("q2", 0), row("q1", 0), row("q2", 1)]
    write_rows(path, rows)
    groups = score.load_pass(path, dict(q1="A", q2="B"), 2)
    assert groups == {"q1": [rows[2], rows[0]], "q2": [rows[1], rows[3]]}
    with path.open("a") as f:
        f.write('{"qid":')
    with pytest.raises(ValueError, match="invalid JSON"):
        score.load_pass(path, dict(q1="A", q2="B"), 2)


def test_fixed_prefix_and_question_validation(tmp_path):
    path = tmp_path / "arc_test.jsonl"
    rows = [{"qid": f"q{i}", "gold": "B", "task": "arc"} for i in range(300)]
    write_rows(path, rows)
    assert list(score.load_questions(path, "arc", "test", 250)) == [r["qid"] for r in rows[:250]]
    for bad, why in [([*rows[:-1], rows[0]], "duplicate"), (rows[:249], "expected"),
                     ([*rows[:-1], dict(rows[-1], gold="E")], "invalid gold")]:
        write_rows(path, bad)
        with pytest.raises(ValueError, match=why):
            score.load_questions(path, "arc", "test", 250)


def test_tie_break_is_independent_of_gold_and_sample_order():
    keys = ["A", "B"] * 4
    winners = []
    for i in range(40):
        a = score.group_vote(keys, "A", "m", "arc", 2, f"q{i}")
        b = score.group_vote(keys[::-1], "C", "m", "arc", 2, f"q{i}")
        assert a["majority"] == b["majority"]
        assert a["majority_expected"] == 0.5 and b["majority_expected"] == 0
        winners.append(a["majority"])
    assert set(winners) == {"A", "B"}


def test_primary_has_all_unreadables_sensitivities_and_expected_credit():
    keys = {"q0": ["A"] * 8, "q1": [None] * 8, "q2": ["B"] * 7 + [None], "q3": ["A", "B"] * 4}
    gold = dict.fromkeys(keys, "A")
    sampled = {q: [row(q, i, k) for i, k in enumerate(answers)] for q, answers in keys.items()}
    greedy = {q: [row(q, key=None if q == "q1" else "A", truncated=q == "q2")] for q in keys}
    report, draws = score.summarize_cell(gold, greedy, [sampled], model="m", task="arc",
                                         weights=score.question_weights(4, 50, "arc"))
    s, p, g = report["sampled"], report["per_question"], report["greedy"]
    assert p["top_count"] == [[8, 0, 7, 4]] and p["maj_correct"][0][1] is False
    assert p["maj_expected"] == [[1, 0, 0, 0.5]]
    assert s["majority_accuracy_expected"]["mean"] == 1.5 / 4
    assert s["headroom"]["mean"] == 1.5 / 4 - 0.75
    assert g["n_unreadable"] == g["n_cutoff"] == 1
    auc = s["auroc"]
    assert auc["mean"] == auroc(p["top_count"][0], p["maj_correct"][0])
    assert auc["sd"] is None and auc["defined_replicates"] == np.isfinite(draws).sum()
    assert sum(auc["classes_by_seed"][0].values()) == 4
    assert s["auroc_no_ties"]["classes_by_seed"] == [{"correct": 1, "wrong": 2}]
    assert sum(s["auroc_readable_majority"]["classes_by_seed"][0].values()) == 3
    assert sum(s["auroc_all_eight_readable"]["classes_by_seed"][0].values()) == 2
    assert s["auroc_shuffled"]["classes_by_seed"] == auc["classes_by_seed"]
    assert s["auroc_by_gold"]["B"]["mean"] is None
    for choices, balanced_sequences in [(2, 70), (4, 2520)]:
        pmf = score.guessing_top_pmf(choices)
        assert sum(pmf) == 1
        assert pmf[8 // choices] == balanced_sequences / choices**8
        assert pmf[8] == choices / choices**8


def test_bootstrap_against_explicit_shared_question_draws():
    top = np.array([[8, 8, 4, 1, 0], [1, 2, 8, 3, 0], [6, 6, 6, 6, 0]])
    y = np.array([[1, 0, 1, 0, 0], [0, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=bool)
    w = score.question_weights(5, 80, "arc")
    expected = []
    for weights in w:
        i = np.repeat(np.arange(5), weights.astype(int))
        expected.append(np.mean([auroc(t[i], c[i]) for t, c in zip(top, y)]))
    np.testing.assert_allclose(score.auc_draws(top, y, w), expected, equal_nan=True)
    assert np.isnan(expected).any()
    np.testing.assert_array_equal(w, score.question_weights(5, 80, "arc"))
    assert not np.array_equal(w, score.question_weights(5, 80, "yesno"))


def synthetic_stage(base: Path, stage: str, n_test=300):
    """Write all five pinned-model paths. No substitute for an experimental result."""
    data, out = base / "data", base / "runs"
    n = 200 if stage == "dev" else n_test
    all_n = 200 if stage == "dev" else 300
    names = ["greedy", "seed0"] if stage == "dev" else ["greedy", *(f"seed{i}" for i in range(5))]
    for task, labels in score.LABELS.items():
        items = [{"qid": f"{task}-{i}", "gold": labels[i % len(labels)], "question": f"Q{i}?",
                  "task": task} for i in range(all_n)]
        write_rows(data / f"{task}_{stage}.jsonl", items)
        for name in names:
            size = 1 if name == "greedy" else 8
            records = [row(it["qid"], j, None if i < 10 and size == 1 else labels[0],
                           truncated=i < 4 and size == 1)
                       for i, it in enumerate(items[:n]) for j in range(size)]
            for model in json.loads(score.PINS.read_text()):
                write_rows(out / model.split("/")[-1] / f"{task}_{stage}.{name}.jsonl", records)
    return data, out


def test_complete_blind_dev_audit_and_boundary(tmp_path):
    data, out = synthetic_stage(tmp_path, "dev")
    initial = score.run("dev", data, out, n_boot=12)
    assert initial["n_passes"] == 20 and initial["seeds"] == [0]
    assert initial["n_completions"] == 18000 and initial["status"] == "pending_review"
    assert initial["measurement_rule_1"]["status"] == "pending_review"
    blind = list(score.json_rows(out / "audit_dev/blind.jsonl"))
    ref = list(score.json_rows(out / "audit_dev/private/key.jsonl"))
    ids = {r["id"] for r in blind}
    assert len(blind) == len(ids) == len(ref) == 2000
    assert all(set(r) == {"id", "task", "text", "answer"} and r["answer"] is None for r in blind)
    assert {r["id"] for r in ref} == ids
    # Synthetic reviewer uses the known fixture, never a production answer key.
    reviews = [{**r, "answer": "unreadable" if r["text"] == "No box" else
                score.LABELS[r["task"]][0]} for r in blind]
    model = next(iter(initial["cells"]))
    changed = [i for i, r in enumerate(ref) if r["model"] == model and r["task"] == "arc"
               and r["reference"] == "A"][:2]
    reviews[changed[0]]["answer"] = "D"
    review_path = out / "audit_dev/reviews.jsonl"
    write_rows(review_path, reviews[::-1])
    passed = score.run("dev", data, out, reviews=review_path, n_boot=8)
    gate = passed["measurement_rule_1"]
    assert gate["status"] == "pass" and gate["cells"][model]["arc"]["n_agree"] == 199
    assert passed["status"] == "complete" and "not verified" in passed["worker_provenance"]
    greedy = passed["cells"][model]["arc"]["greedy"]
    assert (greedy["unreadable_rate"], greedy["cutoff_rate"]) == (0.05, 0.02)
    reviews[changed[1]]["answer"] = "D"
    write_rows(review_path, reviews)
    matches = score.check_reviews(review_path, ref)
    assert score.dev_gate(initial["cells"], matches)["status"] == "fail"
    for key, count in (("n_unreadable", 11), ("n_cutoff", 5)):
        g = initial["cells"][model]["arc"]["greedy"]
        before, g[key] = g[key], count
        assert score.dev_gate(initial["cells"], None)["status"] == "fail"
        g[key] = before


@pytest.mark.parametrize(("review", "why"), [
    ([], "missing"), ([{"id": "id", "answer": None}], "explicit"),
    ([{"id": "id", "answer": "B"}], "explicit"), ([{"id": "old", "answer": "no"}], "unknown"),
    ([{"id": "id", "answer": "yes"}] * 2, "duplicate"),
    ([{"id": "id", "reference": "yes", "answer": "yes"}], "blinded"),
])
def test_reviewer_must_supply_complete_independent_labels(tmp_path, review, why):
    path = tmp_path / "reviews.jsonl"
    write_rows(path, review)
    reference = [{"id": "id", "model": "m", "task": "yesno", "reference": "yes"}]
    with pytest.raises(ValueError, match=why):
        score.check_reviews(path, reference)


@pytest.mark.parametrize("size", [250, 300])
def test_complete_test_and_no_partial_publication(tmp_path, size):
    data, out = synthetic_stage(tmp_path, "test", size)
    argv = ["--data", str(data), "--out", str(out), "--stage", "test"]
    if size == 250:
        argv.extend(["--n-test", "250"])
    score.main(argv)
    dest = out / "score_test.json"
    report = json.loads(dest.read_text())
    assert report["n_passes"] == 60 and report["seeds"] == list(range(5))
    assert report["n_completions"] == size * 410
    assert report["full_e1_gate"] == "not_evaluated"
    for model, tasks in report["cells"].items():
        for task, cell in tasks.items():
            assert cell["n_questions"] == size
            assert sum(cell["gold_counts"].values()) == size
            assert cell["sampled"]["auroc"]["by_seed"] == [0.5] * 5
            assert report["native_contrasts"][task]["paired_best_minus_worst"]["ci95"] == [0., 0.]
    model = next(iter(report["cells"])).split("/")[-1]
    # Stale complete results cannot survive a failed CLI retry.
    (out / model / "arc_test.seed4.jsonl").unlink()
    with pytest.raises(SystemExit) as exc:
        score.main(argv)
    assert exc.value.code != 0
    failure = json.loads(dest.read_text())
    assert failure["status"] == "abstained" and "seed4" in failure["reason"] and "cells" not in failure


def test_worker_recipe_pins_completion_hashes_and_throughput(tmp_path):
    """Use the generation worker's actual recipe builder; no model or network."""
    import e1_generate as worker

    data = tmp_path / "data"
    model, pin = next(iter(json.loads(score.PINS.read_text()).items()))
    path = tmp_path / "arc_dev.seed0.jsonl"
    data_path = data / "arc_dev.jsonl"
    items = [{"qid": f"q{i}", "question": f"Q{i}?", "gold": "B", "task": "arc"} for i in range(200)]
    write_rows(data_path, items)
    write_rows(path, (row(it["qid"], j) for it in items for j in range(8)))
    args = SimpleNamespace(model=model, revision=pin, stage="dev", name="seed0", task="arc",
                           n_test=300, data=data)
    _, recipe = worker.prepare(args)
    meta = {**recipe, "runtime": {"prompt_sha256": "a" * 64}}
    timing = {k: recipe[k] for k in ("pass_id", "model", "revision", "task", "stage", "pass")}
    timing.update(complete=True, attempts=[{"generation_seconds": 35, "complete": False},
                                           {"generation_seconds": 65, "complete": True}],
                  output_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  meta_sha256=worker._fingerprint(meta))
    meta_path, timing_path = path.with_suffix(".meta.json"), path.with_suffix(".timing.json")
    meta_path.write_text(json.dumps(meta))
    timing_path.write_text(json.dumps(timing))
    gold = {i["qid"]: i["gold"] for i in items}

    def checked():
        return score.checked_pass(path, gold, model, pin, "arc", "dev", "seed0",
                                  hashlib.sha256(data_path.read_bytes()).hexdigest(), True)

    groups, info = checked()
    assert len(groups) == 200 and info["completions"] == 1600
    assert info["completions_per_recorded_generation_hour"] == 57600
    meta_path.write_text(json.dumps(dict(meta, revision="b" * 40)))
    with pytest.raises(ValueError, match="revision"):
        checked()
    meta_path.write_text(json.dumps(meta))
    timing_path.write_text(json.dumps(dict(timing, complete=False)))
    with pytest.raises(ValueError, match="incomplete"):
        checked()
    timing_path.write_text(json.dumps(timing))
    write_rows(path, (row(it["qid"], j, key="C") for it in items for j in range(8)))
    with pytest.raises(ValueError, match="checksum"):
        checked()


def test_changed_audit_text_is_not_credited(tmp_path):
    (blind, key), = score.audit_rows("m", "rev", "arc", {"q": "A"}, {"q": [row()]})
    path = tmp_path / "reviews.jsonl"
    write_rows(path, [{**blind, "text": r"\boxed{B}", "answer": "A"}])
    with pytest.raises(ValueError, match="blinded reviewer row"):
        score.check_reviews(path, [key])


def test_one_class_seed_never_silently_disappears():
    gold = {"q1": "A", "q2": "A", "q3": "B"}
    greedy = {q: [row(q)] for q in gold}
    always_a = {q: [row(q, i) for i in range(8)] for q in gold}
    always_right = {q: [row(q, i, key=g) for i in range(8)] for q, g in gold.items()}
    c, _ = score.summarize_cell(gold, greedy, [always_a, always_right], model="m", task="arc",
                                weights=score.question_weights(3, 10, "arc"))
    measurement = c["sampled"]["auroc"]
    assert measurement["by_seed"] == [0.5, None]
    assert measurement["mean"] is measurement["sd"] is measurement["ci95"] is None
    assert measurement["defined_replicates"] == 0
    assert measurement["classes_by_seed"] == [{"correct": 2, "wrong": 1}, {"correct": 3, "wrong": 0}]
