"""Score the two native E1 datasets on CPU. Run from the repository root.

    PYTHONPATH=src python scripts/e1_score.py --stage dev
    # Give ONLY audit_dev/blind.jsonl to the reviewer. On a copy, fill every
    # answer with A/B/C/D, yes/no, or the literal string "unreadable".
    PYTHONPATH=src python scripts/e1_score.py --stage dev --reviews runs/e1_v1/audit_dev/reviews.jsonl
    PYTHONPATH=src python scripts/e1_score.py --stage test  # add --n-test 250 for the fallback

The authoritative output is <out>/score_{dev,test}.json. Incomplete inputs
produce an abstention (exit 2), never a complete-case estimate. A development
run without --reviews exports the sheet and cannot pass rule 1. Its private
reference is audit_dev/private/key.jsonl. A failed rule 1 exits 1. Test scoring
describes the native cells; it does not certify the full gate or authorize GPU
jobs. The pass hashes, reader fingerprint, per-question data and class counts
are in the report. Raw-only imports cannot verify checkpoint revisions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np

from e1_jobs import PINS, TASKS
from introspect.metrics import auroc, group_stats

LABELS = {"arc": ("A", "B", "C", "D"), "yesno": ("yes", "no")}
GROUP = 8
AUDIT_N = 200
_BOX = re.compile(r"\\boxed\s*\{")
_TEXT = re.compile(r"\\text\s*\{([^{}]*)\}")
_PUNCT = " \t\r\n.,;:!?()[]'\"“”‘’"


def read_key(text: str, task: str) -> str | None:
    """Only the final literal box. Never rescue an empty, open or invalid final box."""
    end = None
    for match in _BOX.finditer(text):
        end = match.end()
    if end is None:
        return None
    depth = 1
    for i in range(end, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            s = text[end:i].strip(_PUNCT)
            wrap = _TEXT.fullmatch(s)
            if wrap:
                s = wrap[1].strip(_PUNCT)
            key = s.upper() if task == "arc" else s.lower()
            return key if key in LABELS[task] else None
    return None


def json_rows(path: Path, checksum=None):
    with path.open("rb") as f:
        for line_no, line in enumerate(f, 1):
            if checksum is not None:
                checksum.update(line)
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            yield row


def load_questions(path: Path, task: str, stage: str, n_test: int, checksum=None) -> dict[str, str]:
    # The 250-question stop rule is the first 250 rows of the fixed test order.
    gold = {}
    for i, row in enumerate(json_rows(path, checksum), 1):
        qid, label = row.get("qid"), row.get("gold")
        if not isinstance(qid, str) or not qid.strip() or qid in gold:
            raise ValueError(f"{path}:{i}: invalid or duplicate qid")
        if row.get("task", task) != task or label not in LABELS[task]:
            raise ValueError(f"{path}:{i}: wrong task or invalid gold")
        gold[qid] = label
    n = AUDIT_N if stage == "dev" else n_test
    allowed = {AUDIT_N} if stage == "dev" else {300, n_test}
    if len(gold) not in allowed:
        raise ValueError(f"{path}: expected {sorted(allowed)} questions, found {len(gold)}")
    return dict(list(gold.items())[:n])


def load_pass(path: Path, gold: dict, size: int, checksum=None) -> dict[str, list[dict]]:
    groups = {qid: [None] * size for qid in gold}
    for i, row in enumerate(json_rows(path, checksum), 1):
        qid, sample = row.get("qid"), row.get("sample")
        if not isinstance(qid, str) or qid not in groups:
            raise ValueError(f"{path}:{i}: unexpected qid {qid!r}")
        if type(sample) is not int or not 0 <= sample < size:
            raise ValueError(f"{path}:{i}: invalid sample index {sample!r}")
        if groups[qid][sample] is not None:
            raise ValueError(f"{path}:{i}: duplicate ({qid!r}, {sample})")
        if (not isinstance(row.get("text"), str) or type(row.get("truncated")) is not bool
                or type(row.get("n_tokens")) is not int or not 0 <= row["n_tokens"] <= 1024):
            raise ValueError(f"{path}:{i}: invalid text, truncated or n_tokens")
        groups[qid][sample] = row
    for qid, group in groups.items():
        if None in group:
            raise ValueError(f"{path}: missing ({qid!r}, {group.index(None)})")
    return groups


def digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def worker_fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=1)
def worker_config():
    import yaml
    from e1_generate import CONFIG
    return yaml.safe_load(CONFIG.read_text())


def checked_pass(path, gold, model, revision, task, stage, name, data_hash, sidecars):
    """If worker sidecars are available, verify the identities and hashes of the bytes scored."""
    sampled = name != "greedy"
    size = GROUP if sampled else 1
    sha = hashlib.sha256()
    groups = load_pass(path, gold, size, sha)
    info = {"completions": size * len(gold), "output_sha256": sha.hexdigest()}
    if not sidecars:
        return groups, info
    from e1_generate import ENDINGS, X
    cfg = worker_config()
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    timing = json.loads(path.with_suffix(".timing.json").read_text())
    identity = {"model": model, "revision": revision, "task": task, "stage": stage, "pass": name}
    expected = {**identity, "data_sha256": data_hash, "n_items": len(gold),
                "qids_sha256": worker_fingerprint(list(gold)), "seed": int(name[4:]) if sampled else 0,
                "instruction": cfg["instruction"].removesuffix(X) + ENDINGS[task],
                "batch_prompts": cfg["models"][model]["batch_sampled" if sampled else "batch_greedy"],
                "template_kwargs": {"date_string": "26 Jul 2024"}, "dtype": "bfloat16", "device": "cuda",
                "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0},
                "decoding": {"n": size, "max_new_tokens": 1024, "do_sample": sampled}}
    if (not isinstance(meta, dict) or not isinstance(timing, dict)
            or any(meta.get(k) != v for k, v in expected.items())
            or any(timing.get(k) != v for k, v in identity.items())):
        raise ValueError(f"{path}: worker model/revision, split, pass or decoding differs")
    recipe = {k: v for k, v in meta.items() if k not in ("pass_id", "runtime")}
    attempts = timing.get("attempts")
    runtime = meta.get("runtime")
    if (not isinstance(runtime, dict) or not isinstance(runtime.get("prompt_sha256"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", runtime["prompt_sha256"])
            or meta.get("pass_id") != worker_fingerprint(recipe)
            or timing.get("pass_id") != meta["pass_id"] or timing.get("complete") is not True
            or timing.get("output_sha256") != sha.hexdigest()
            or timing.get("meta_sha256") != worker_fingerprint(meta)
            or not isinstance(attempts, list) or not attempts
            or not all(isinstance(a, dict) for a in attempts)
            or attempts[-1].get("complete") is not True):
        raise ValueError(f"{path}: incomplete or inconsistent worker publication/checksum")
    seconds = [a.get("generation_seconds") for a in attempts]
    if any(type(s) not in (int, float) or not math.isfinite(s) or s < 0 for s in seconds):
        raise ValueError(f"{path}: invalid worker generation timing")
    recorded = sum(seconds)
    info.update(pass_id=meta["pass_id"], prompt_sha256=runtime["prompt_sha256"],
                recorded_generation_seconds=recorded,
                completions_per_recorded_generation_hour=3600 * info["completions"] / recorded
                if recorded else None)
    return groups, info


def group_vote(keys, gold: str, model: str, task: str, seed: int, qid: str) -> dict:
    # A group's uniform choice among sorted winners cannot depend on gold, row
    # order, which other groups tied, or which bootstrap sample contains it.
    rng = np.random.default_rng(int(digest("tie", model, task, seed, qid)[:16], 16))
    return group_stats(keys, rng, gold=gold)


def question_weights(n: int, n_boot: int, task: str) -> np.ndarray:
    """One draw of n questions per replicate; shared by seeds/models, independent by task."""
    rng = np.random.default_rng([0, TASKS.index(task)])
    draw = rng.integers(n, size=(n_boot, n)) + n * np.arange(n_boot)[:, None]
    return np.bincount(draw.ravel(), minlength=n_boot * n).reshape(n_boot, n).astype(float)


def auc_draws(top: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Mean of seed AUROCs, not a pooled AUROC. Count pairs by top-count bin.

    A replicate lacking either class in ANY seed is undefined, never a mean of
    the surviving seeds. Agreement-score ties between positive/negative groups
    earn half credit (distinct from a tie among answers within a group).
    """
    k = GROUP + 1
    by_seed = []
    for counts, y in zip(top, labels):
        bins = np.eye(2 * k)[counts + k * y.astype(int)]
        neg, pos = np.split(weights @ bins, 2, axis=1)
        numerator = (pos * (neg.cumsum(axis=1) - 0.5 * neg)).sum(axis=1)
        denom = pos.sum(axis=1) * neg.sum(axis=1)
        by_seed.append(np.divide(numerator, denom, out=np.full_like(denom, np.nan),
                                 where=denom != 0))
    return np.mean(by_seed, axis=0)


def interval(draws: np.ndarray) -> dict:
    valid = draws[np.isfinite(draws)]
    return {"ci95": np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
            "defined_replicates": len(valid), "n_replicates": len(draws)}


def seed_stats(values, reference=0.0) -> dict:
    a = np.array(values, dtype=float)
    finite = np.isfinite(a)
    return {"by_seed": [float(x) if ok else None for x, ok in zip(a, finite)],
            "mean": float(a.mean()) if finite.all() else None,
            "sd": float(a.std(ddof=1)) if len(a) > 1 and finite.all() else None,
            "n_above_reference": int((a > reference).sum()), "reference": reference}


def auc_stats(top, correct, mask) -> dict:
    ys = [y[m] for y, m in zip(correct, mask)]
    return {**seed_stats([auroc(t[m], y) for t, m, y in zip(top, mask, ys)], 0.5),
            "classes_by_seed": [{"correct": int(y.sum()), "wrong": int((~y).sum())} for y in ys]}


def guessing_top_pmf(n_choices):
    """Exact top-count probabilities for eight independent uniform guesses."""
    counts = np.zeros(GROUP + 1)

    def assign(left, choices, top, ways):
        if choices == 1:
            counts[max(top, left)] += ways
            return
        for used in range(left + 1):
            assign(left - used, choices - 1, max(top, used), ways * math.comb(left, used))

    assign(GROUP, n_choices, 0, 1)
    return (counts / n_choices**GROUP).tolist()


def summarize_cell(gold: dict, greedy: dict, sample_passes, *, model: str, task: str,
                   weights: np.ndarray) -> tuple[dict, np.ndarray]:
    """Input rows have been validated; sampled passes may be streamed one seed at a time."""
    qids = list(gold)
    labels = np.array(list(gold.values()))
    g_rows = [greedy[q][0] for q in qids]
    g_keys = [read_key(r["text"], task) for r in g_rows]
    g_right = np.array([a == b for a, b in zip(g_keys, labels)])
    g_cut = sum(r["truncated"] for r in g_rows)
    n = len(qids)
    gold_counts = Counter(labels)
    chance = max(gold_counts.values()) / n if task == "yesno" else 0.25
    accuracy_boot = weights @ g_right / n
    g = {"accuracy": float(g_right.mean()), **interval(accuracy_boot),
         "n_unreadable": g_keys.count(None), "unreadable_rate": g_keys.count(None) / n,
         "n_readable": n - g_keys.count(None), "readable_rate": 1 - g_keys.count(None) / n,
         "n_cutoff": g_cut, "cutoff_rate": g_cut / n,
         "mean_tokens": float(np.mean([r["n_tokens"] for r in g_rows])),
         "answer_counts": {k: g_keys.count(k) for k in LABELS[task]}}
    g["above_guessing"] = g["ci95"][0] > chance
    # The card compares the accuracy interval to the observed baseline.
    # Also show the paired gap, recomputing the majority-class baseline on
    # each resampled StrategyQA cohort rather than treating prevalence as known.
    yes_fraction = weights @ (labels == "yes") / n
    baseline_boot = np.maximum(yes_fraction, 1 - yes_fraction) if task == "yesno" else chance
    g["paired_gap_over_guessing"] = {"gap": g["accuracy"] - chance,
                                     **interval(accuracy_boot - baseline_boot)}
    g["answer_shares_all_questions"] = {k: v / n for k, v in g["answer_counts"].items()}
    g["accuracy_by_gold"] = {k: float(g_right[labels == k].mean()) if gold_counts[k] else None
                             for k in LABELS[task]}
    g["balanced_accuracy"] = (float(np.mean(list(g["accuracy_by_gold"].values())))
                              if all(gold_counts[k] for k in LABELS[task]) else None)

    fields = ("majority", "top_count", "majority_expected", "tie", "n_distinct",
              "n_distinct_singleton", "n_correct", "n_readable")
    data = {field: [] for field in fields}
    cutoff, tokens = [], []
    for seed, groups in enumerate(sample_passes):
        stats = [group_vote([read_key(r["text"], task) for r in groups[q]], gold[q],
                            model, task, seed, q) for q in qids]
        for field in fields:
            data[field].append([s[field] for s in stats])
        cutoff.append([np.mean([r["truncated"] for r in groups[q]]) for q in qids])
        tokens.append([np.mean([r["n_tokens"] for r in groups[q]]) for q in qids])
    a = {k: np.array(v) for k, v in data.items()}
    top, tie, expected = a["top_count"], a["tie"], a["majority_expected"]
    right = a["majority"] == labels[None, :]
    all_groups = np.ones_like(right, dtype=bool)
    auc_boot = auc_draws(top, right, weights)
    primary = auc_stats(top, right, all_groups)
    primary.update(interval(auc_boot))
    if primary["mean"] is None:
        primary["ci95"] = None

    def sampled_stat(values):
        v = np.asarray(values, dtype=float)
        return {**seed_stats(v.mean(axis=1)), **interval(weights @ v.mean(axis=0) / n)}

    shuffled = np.array([np.random.default_rng([0, 99, s]).permutation(y)
                         for s, y in enumerate(right)])
    sampled = {"auroc": primary, "auroc_no_ties": auc_stats(top, right, ~tie),
               "auroc_readable_majority": auc_stats(top, right, top > 0),
               "auroc_all_eight_readable": auc_stats(top, right, a["n_readable"] == GROUP),
               "auroc_shuffled": auc_stats(top, shuffled, all_groups),
               "auroc_by_gold": {k: auc_stats(top, right, all_groups & (labels == k))
                                 for k in LABELS[task]},
               "majority_accuracy_expected": sampled_stat(expected),
               "majority_accuracy_random_tiebreak": sampled_stat(right),
               "sample_accuracy": sampled_stat(a["n_correct"] / GROUP),
               "headroom": sampled_stat(expected - g_right),
               "vote_gain": sampled_stat(expected - a["n_correct"] / GROUP),
               "tie_rate": sampled_stat(tie), "top_share": sampled_stat(top / GROUP),
               "distinct_readable": sampled_stat(a["n_distinct"]),
               "distinct_unreadable_as_singletons": sampled_stat(a["n_distinct_singleton"]),
               "unreadable_rate": sampled_stat(1 - a["n_readable"] / GROUP),
               "cutoff_rate": sampled_stat(cutoff), "mean_tokens": sampled_stat(tokens),
               "uniform_guess_top_count_pmf": guessing_top_pmf(len(LABELS[task])),
               "top_count_histogram_by_seed": [np.bincount(t, minlength=GROUP + 1).tolist()
                                               for t in top]}
    return {"n_questions": n, "gold_counts": {k: int(gold_counts[k]) for k in LABELS[task]},
            "guessing_baseline": chance, "greedy": g, "sampled": sampled,
            "per_question": {"qids": qids, "gold": labels.tolist(), "greedy_correct": g_right.tolist(),
                             "top_count": top.tolist(), "maj_correct": right.tolist(),
                             "maj_expected": expected.tolist(), "tie": tie.tolist()}}, auc_boot


def audit_rows(model: str, revision: str, task: str, gold: dict, greedy: dict):
    """Every dev greedy completion, including every non-obvious one; no inferred human labels."""
    for qid, label in gold.items():
        text = greedy[qid][0]["text"]
        aid = digest("e1-dev-greedy", model, revision, task, qid, text)[:32]
        key = read_key(text, task) or "unreadable"
        yield ({"id": aid, "task": task, "text": text, "answer": None},
               {"id": aid, "model": model, "task": task, "qid": qid, "gold": label,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "reference": key})


def check_reviews(path: Path, reference: list[dict]) -> Counter:
    by_id = {r["id"]: r for r in reference}
    seen, matches = set(), Counter()
    for i, row in enumerate(json_rows(path), 1):
        aid = row.get("id")
        if not isinstance(aid, str) or aid not in by_id or aid in seen:
            raise ValueError(f"{path}:{i}: unknown or duplicate audit id")
        ref = by_id[aid]
        if (set(row) - {"id", "task", "text", "answer"}
                or row.get("task", ref["task"]) != ref["task"]
                or ("text" in row and (not isinstance(row["text"], str)
                    or hashlib.sha256(row["text"].encode()).hexdigest() != ref["text_sha256"]))):
            raise ValueError(f"{path}:{i}: expected a blinded reviewer row")
        answer = row.get("answer")
        if answer not in (*LABELS[ref["task"]], "unreadable"):
            raise ValueError(f"{path}:{i}: missing or invalid explicit reviewer answer")
        seen.add(aid)
        matches[ref["model"], ref["task"]] += int(answer == ref["reference"])
    if len(seen) != len(reference):
        raise ValueError(f"{path}: missing {len(reference) - len(seen)} reviewer answers")
    return matches


def atomic_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(text)
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def dev_gate(cells, matches: Counter | None):
    all_pass, detail = True, {}
    for model, tasks in cells.items():
        detail[model] = {}
        for task, cell in tasks.items():
            g = cell["greedy"]
            n = cell["n_questions"]
            ok_rates = (n == AUDIT_N and g["n_unreadable"] * 100 <= n * 5
                        and g["n_cutoff"] * 100 <= n * 2)
            agree = matches[model, task] if matches is not None else None
            status = ("fail" if not ok_rates or (agree is not None and agree < AUDIT_N - 1)
                      else "pending_review" if agree is None else "pass")
            detail[model][task] = {"n_required": AUDIT_N, "n_agree": agree, "status": status}
            all_pass &= status == "pass"
    statuses = {c["status"] for d in detail.values() for c in d.values()}
    return {"status": "pass" if all_pass else "fail" if "fail" in statuses else "pending_review",
            "cells": detail}


def native_contrasts(cells, boot):
    result = {}
    for task in TASKS:
        aucs = {m: data[task]["sampled"]["auroc"]["mean"] for m, data in cells.items()}
        spread = None
        if all(x is not None for x in aucs.values()):
            ordered = sorted(aucs, key=aucs.get)
            lo, hi = ordered[0], ordered[-1]
            spread = {"best": hi, "worst": lo, "gap": aucs[hi] - aucs[lo],
                      **interval(boot[hi, task] - boot[lo, task]),
                      "inference": "descriptive: extremes selected after observing the data"}
        result[task] = {"n_above_guessing": sum(r[task]["greedy"]["above_guessing"]
                                                for r in cells.values()),
                        "paired_best_minus_worst": spread}
    return result


def run(stage: str, data: Path, out: Path, n_test=300, reviews: Path | None = None, n_boot=2000):
    if stage not in ("dev", "test") or n_test not in (250, 300) or n_boot < 1:
        raise ValueError("invalid stage, n_test or bootstrap count")
    if stage != "dev" and reviews is not None:
        raise ValueError("--reviews applies only to the development audit")
    models = json.loads(PINS.read_text())
    if (not isinstance(models, dict) or len(models) != 5
            or len({m.rsplit("/", 1)[-1] for m in models}) != 5
            or not all(isinstance(rev, str) and re.fullmatch(r"[a-f0-9]{40}", rev)
                       for rev in models.values())):
        raise ValueError(f"{PINS}: expected five distinct pinned models")
    seeds = [0] if stage == "dev" else list(range(5))
    names = ["greedy", *(f"seed{s}" for s in seeds)]
    checksums = {t: hashlib.sha256() for t in TASKS}
    questions = {t: load_questions(data / f"{t}_{stage}.jsonl", t, stage, n_test, checksums[t])
                 for t in TASKS}
    data_hash = {t: sha.hexdigest() for t, sha in checksums.items()}
    manifest_path = data / "MANIFEST"
    if manifest_path.exists():
        manifest = {name: sha for sha, name in (line.split(maxsplit=1)
                    for line in manifest_path.read_text().splitlines())}
        for task in TASKS:
            if manifest.get(f"{task}_{stage}.jsonl") != data_hash[task]:
                raise ValueError(f"{manifest_path}: checksum mismatch for {task}_{stage}.jsonl")
    paths = {(m, t, p): out / m.rsplit("/", 1)[-1] / f"{t}_{stage}.{p}.jsonl"
             for m in models for t in TASKS for p in names}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError(f"missing {len(missing)} required pass(es): {', '.join(missing)}")
    # Raw JSONL can be scored on its own. Never silently mix a partially
    # transferred worker publication with verified passes.
    sidecars = any(path.with_suffix(suffix).exists() for path in paths.values()
                   for suffix in (".meta.json", ".timing.json"))
    cells, boot, audit = {}, {}, []
    weights = {t: question_weights(len(q), n_boot, t) for t, q in questions.items()}
    for model, revision in models.items():
        cells[model] = {}
        for task, gold in questions.items():
            artifacts = {}

            def load(name):
                rows, artifacts[name] = checked_pass(paths[model, task, name], gold, model,
                                                     revision, task, stage, name, data_hash[task],
                                                     sidecars)
                return rows

            greedy = load("greedy")
            sampled = (load(f"seed{s}") for s in seeds)
            cells[model][task], boot[model, task] = summarize_cell(
                gold, greedy, sampled, model=model, task=task, weights=weights[task])
            if sidecars and len({a["prompt_sha256"] for a in artifacts.values()}) != 1:
                raise ValueError(f"{model} {task}: rendered prompts differ between passes")
            cells[model][task]["passes"] = artifacts
            if stage == "dev":
                audit.extend(audit_rows(model, revision, task, gold, greedy))
    report = {"stage": stage, "status": "complete", "pass_coverage": "complete", "seeds": seeds,
              "seed_scope": "seed 0 only" if stage == "dev" else "five sampled seeds",
              "expected_model_pins": models, "n_passes": len(paths), "group_size": GROUP,
              "n_completions": sum(info["completions"] for cell in cells.values()
                                   for r in cell.values() for info in r["passes"].values()),
              "data_sha256": data_hash, "checked_data_manifest": manifest_path.exists(),
              "worker_provenance": "verified" if sidecars else "raw rows only; revisions not verified",
              "reader_sha256": digest(inspect.getsource(read_key), _BOX.pattern, _TEXT.pattern,
                                      _PUNCT, LABELS),
              "primary": "unconditional mean of per-seed AUROCs: top count vs random-tie majority correctness",
              "bootstrap": "95% percentile; resample questions together across seeds and models within task",
              "cells": cells, "full_e1_gate": "not_evaluated"}
    if stage == "dev":
        audit.sort(key=lambda pair: pair[0]["id"])
        blind, reference = zip(*audit)
        folder = out / "audit_dev"
        # Never destroy the reviewer's work if the blind sheet was edited in place.
        blind_path = folder / "blind.jsonl"
        if reviews is None or reviews.resolve() != blind_path.resolve():
            blind_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in blind)
            if blind_path.exists() and blind_path.read_text() != blind_text:
                raise ValueError(f"{blind_path} differs: preserve your review and use a fresh audit directory")
            if not blind_path.exists():
                atomic_text(blind_path, blind_text)
        matches = None if reviews is None else check_reviews(reviews, reference)
        atomic_text(folder / "private" / "key.jsonl",
                    "".join(json.dumps(r) + "\n" for r in reference))
        report["measurement_rule_1"] = dev_gate(cells, matches)
        if report["measurement_rule_1"]["status"] != "pass":
            report["status"] = report["measurement_rule_1"]["status"]
    else:
        contrasts = native_contrasts(cells, boot)
        report["native_contrasts"] = contrasts
        report["above_guessing_rule_2"] = all(v["n_above_guessing"] >= 4 for v in contrasts.values())
        report["unpaired_arc_minus_yesno_auroc"] = {}
        for model in models:
            a, b = (cells[model][t]["sampled"]["auroc"]["mean"] for t in TASKS)
            report["unpaired_arc_minus_yesno_auroc"][model] = {
                "gap": a - b if a is not None and b is not None else None,
                **interval(boot[model, "arc"] - boot[model, "yesno"])}
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--stage", required=True, choices=("dev", "test"))
    cli.add_argument("--data", type=Path, default=Path("data/e1_v1"))
    cli.add_argument("--out", type=Path, default=Path("runs/e1_v1"))
    cli.add_argument("--n-test", type=int, default=300, choices=(250, 300))
    cli.add_argument("--reviews", type=Path, help="fully labeled development blind sheet (JSONL)")
    args = cli.parse_args(argv)
    path = args.out / f"score_{args.stage}.json"
    try:
        report = run(args.stage, args.data, args.out, args.n_test, args.reviews)
    except (ValueError, OSError) as exc:
        atomic_text(path, json.dumps({"stage": args.stage, "status": "abstained",
                                      "reason": str(exc)}, indent=2) + "\n")
        cli.exit(2, f"Abstained: {exc}\n{path}\n")
    atomic_text(path, json.dumps(report, allow_nan=False) + "\n")
    print(path)
    if args.stage == "dev":
        status = report["measurement_rule_1"]["status"]
        print(f"Development measurement rule: {status}. Blind reviewer sheet: {args.out}/audit_dev/blind.jsonl")
        if status == "fail":
            cli.exit(1)


if __name__ == "__main__":
    main()
