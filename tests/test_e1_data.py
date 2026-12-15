import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

import e1_data as e1


def arc(qid, question, labels="ABCD", answer="A"):
    return {"id": qid, "question": question, "answerKey": answer,
            "choices": {"label": list(labels), "text": ["choice " + c for c in labels]}}


def yn(qid, question, answer=False):
    return {"qid": qid, "question": question, "answer": answer}


def test_arc_filter_and_reletter_in_original_display_order():
    rows = e1.arc_rows([arc("v", "What?", "3142", "4"), arc("x", "Skip", "ABC"),
                        arc("y", "Skip", "ABCDE")], "validation")
    assert rows == [{"qid": "arc-validation-v", "task": "arc", "gold": "C",
                     "question": "What?\n\nA. choice 3\nB. choice 1\nC. choice 4\nD. choice 2"}]
    with pytest.raises(ValueError, match="labels or answer"):
        e1.arc_rows([arc("d", "What?", "AABD")], "test")
    with pytest.raises(ValueError, match="labels or answer"):
        e1.arc_rows([arc("d", "What?", answer="E")], "test")
    broken = arc("d", "What?")
    broken["choices"]["text"].pop()
    with pytest.raises(ValueError, match="unequal"):
        e1.arc_rows([broken], "test")


def test_normalized_stem_removes_only_the_rendered_suffix():
    q = "Paragraph one.\n\nＷｈｙ  WATER?"
    a = e1.arc_rows([arc("a", q)], "test")[0]
    b = {"task": "arcyn", "qid": "b",
         "question": " paragraph one.  \n Why water? \n\nProposed answer: yes\n\nIs the proposed answer correct?"}
    assert e1.stem(a) == e1.stem(b) == "paragraph one. why water?"
    assert e1.overlap({"arc_dev": [a]}, [b], "arcyn")["overlap"]["arc_dev"] == {
        "count": 1, "e1_qids": ["arc-test-a"]}
    with pytest.raises(ValueError, match="option block"):
        e1.stem({"qid": "bad", "task": "arc", "question": "What?"})


def test_yesno_dedup_never_guesses_or_combines_conflicting_labels():
    rows = e1.yesno_rows([yn("b", "Will it Rain? "), yn("a", " WILL  it rain?")])
    assert [r["qid"] for r in e1.unique_stems(rows)] == ["sqa-a"]
    with pytest.raises(ValueError, match="conflicting"):
        e1.unique_stems([rows[0], {**rows[1], "gold": "yes"}])
    with pytest.raises(ValueError, match="duplicate source qid"):
        e1.unique_stems(rows + rows)
    with pytest.raises(ValueError, match="boolean"):
        e1.yesno_rows([yn("c", "Missing?", None)])


def test_splits_ignore_input_reordering_and_sample_both_yesno_partitions():
    raw = {"arc_test": [arc("a", "Which?"), arc("b", "Other?"), arc("c", "WHICH?")],
           "arc_validation": [arc("d", " which? "), arc("e", "First?"), arc("f", "Second?")],
           "yesno_train": [yn("a", "Share?"), yn("c", "C?"), yn("d", "D?")],
           "yesno_test": [yn("b", " SHARE? "), yn("e", "E?")]}
    gsm = [{"qid": f"gsm8k-test-{i}"} for i in range(1319)]
    chosen, stats = e1.cohorts(raw, gsm, dev=2, test=2)
    assert (chosen, stats) == e1.cohorts({k: list(reversed(v)) for k, v in raw.items()},
                                         gsm, dev=2, test=2)
    for task in ("arc", "yesno"):
        combined = chosen[f"{task}_dev"] + chosen[f"{task}_test"]
        assert len(set(map(e1.stem, combined))) == len({r["qid"] for r in combined}) == 4
    assert stats["arc_validation_stems_excluded_by_official_test"] == 1
    assert stats["arc_within_partition_duplicate_stems_removed"]["test"] == 1
    assert stats["yesno_combined_unique_stems"] == 4
    assert {r["qid"] for r in chosen["yesno_test"] + chosen["yesno_dev"]} == {
        "sqa-a", "sqa-c", "sqa-d", "sqa-e"}
    with pytest.raises(ValueError, match="1,319 unique"):
        e1.cohorts(raw, gsm[:-1] + [gsm[0]], dev=2, test=2)
    with pytest.raises(ValueError, match="cannot draw"):
        e1.draw(gsm[:1], 2)


def test_bad_cache_or_saved_source_is_not_silently_refetched(monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("unexpected download")

    monkeypatch.setattr(e1, "urlopen", no_network)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        saved = root / "saved"
        pin = e1.Pin("org/source", "revision", "file.parquet", e1.sha(b"correct"))
        with pytest.raises(FileNotFoundError, match="offline"):
            e1.source_bytes(pin, saved, root, True)
        cache = root / "datasets--org--source/snapshots/revision/file.parquet"
        cache.parent.mkdir(parents=True)
        cache.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="expected SHA-256"):
            e1.source_bytes(pin, saved, root, False)
        cache.write_bytes(b"correct")
        assert e1.source_bytes(pin, saved, root, True) == b"correct"
        saved.write_bytes(b"wrong")
        with pytest.raises(ValueError, match="expected SHA-256"):
            e1.source_bytes(pin, saved, root, True)
        assert saved.read_bytes() == b"wrong"


def test_publish_is_noop_on_rerun_and_preflights_before_repairing():
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        files = {"first": b"a", "sources/second": b"b", "MANIFEST": b"m"}
        e1.publish(root, files)
        before = {name: (root / name).stat().st_mtime_ns for name in files}
        e1.publish(root, files)
        assert {name: (root / name).stat().st_mtime_ns for name in files} == before
        (root / "first").unlink()
        (root / "sources/second").write_bytes(b"changed")
        with pytest.raises(ValueError, match="expected SHA-256"):
            e1.publish(root, files)
        assert not (root / "first").exists()
        assert (root / "sources/second").read_bytes() == b"changed"
        (root / "sources/second").unlink()
        e1.publish(root, files)
        assert all((root / k).read_bytes() == v for k, v in files.items())


def test_materialized_fingerprints_and_e0_alignment():
    out = e1.ROOT / "data/e1_v1"
    if not out.exists():
        pytest.skip("optional ignored snapshot; run python scripts/e1_data.py to verify it")
    manifest = dict(line.split("  ")[::-1] for line in (out / "MANIFEST").read_text().splitlines())
    assert set(manifest) == {"arc_dev.jsonl", "arc_test.jsonl", "yesno_dev.jsonl", "yesno_test.jsonl",
                             "gsm8k_subset.jsonl", "provenance.json"}
    assert all(hashlib.sha256((out / k).read_bytes()).hexdigest() == v for k, v in manifest.items())
    meta = json.loads((out / "provenance.json").read_bytes())
    for name, pin in e1.PINS.items():
        source = meta["sources"][name]
        assert source["revision"] == pin.revision and source["sha256"] == pin.sha256
        assert hashlib.sha256((out / source["saved"]).read_bytes()).hexdigest() == pin.sha256
    for task in ("arc", "yesno"):
        pairs = []
        for split, expected in (("dev", 200), ("test", 300)):
            path = out / f"{task}_{split}.jsonl"
            rows = e1.read_lines(path.read_bytes())
            assert len(rows) == expected
            assert all(set(r) == {"qid", "task", "question", "gold"} and r["task"] == task for r in rows)
            assert {r["gold"] for r in rows} == (set("ABCD") if task == "arc" else {"yes", "no"})
            if split == "test":
                prefix = b"".join(path.read_bytes().splitlines(keepends=True)[:250])
                assert e1.sha(prefix) == meta["cohorts"][f"{task}_test"]["first_250_sha256"]
            pairs.extend(rows)
        assert len({r["qid"] for r in pairs}) == len(set(map(e1.stem, pairs))) == 500
    full = e1.read_lines((e1.ROOT / e1.GSM_FILE).read_bytes())
    indices = np.random.default_rng(0).permutation(1319)[:300]
    assert e1.read_lines((out / "gsm8k_subset.jsonl").read_bytes()) == [
        {"qid": full[i]["qid"]} for i in indices]
    # Distinguish E3's selected 100 from the superset in the old 300-question eval file.
    history = meta["prior_cohorts"]
    old_pool = history["data/review_v1/yesno_eval.jsonl"]
    e3_plan = history["runs/agreement_sweep_v1/plan.json"]
    if "tasks" in e3_plan and "overlap" in old_pool:
        subset = e3_plan["tasks"]["yesno"]
        assert subset["rows"] == 100 and old_pool["rows"] == 300
        for key in ("yesno_dev", "yesno_test"):
            assert set(subset["overlap"][key]["e1_qids"]) <= set(old_pool["overlap"][key]["e1_qids"])
