"""Step 0: measure untrained models. No training.

For each model and question set: one greedy answer per question, and several
independent groups of sampled answers per question (temperature 1.0).

    python scripts/step0.py generate --model Qwen/Qwen2.5-0.5B-Instruct
    python scripts/step0.py analyze  --model Qwen/Qwen2.5-0.5B-Instruct
    python scripts/step0.py report
    python scripts/step0.py dump     --model Qwen/Qwen2.5-0.5B-Instruct --split gsm8k_test

Passes are named ``greedy`` and ``seed<k>``; any name starting with ``greedy``
(for example ``greedy_rerun``) is decoded greedily.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import yaml

from scipy.stats import spearmanr

from introspect.answers import (extract_boxed, extract_last_number, gold_key, number_key,
                                read_answer)
from introspect.data import SPLIT_TASK, load_split
from introspect.metrics import auroc, bootstrap_ci, group_stats, measured_gate, reliability_curve


def slug(model: str) -> str:
    return model.split("/")[-1]


def load_pass(path: Path) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    with path.open() as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:  # partly written last line
                continue
            groups.setdefault(record["qid"], []).append(record)
    for records in groups.values():
        records.sort(key=lambda r: r["sample"])
    return groups


# ---------------------------------------------------------------- generate


def cmd_generate(args, cfg) -> None:
    import torch

    from introspect.generate import (Decoding, build_prompts, check_plain_decoding, load_model,
                                     pick_device, run_pass)

    device = pick_device()
    tokenizer, model = load_model(args.model, device)
    batch_cfg = cfg["models"].get(args.model, {})
    run_dir = Path(args.out) / slug(args.model)
    run_dir.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else device
    passes = args.passes or ["greedy"] + [f"seed{s}" for s in cfg["seeds"]]

    for split in args.splits or cfg["splits"]:
        task = SPLIT_TASK[split]
        items = load_split(split, args.data, args.limit)
        prompts = build_prompts(tokenizer, [it["question"] for it in items], cfg["instruction"],
                                cfg.get("template_kwargs"))
        (run_dir / f"prompt_example.{task}.txt").write_text(prompts[0])
        for name in passes:
            greedy = name.startswith("greedy")
            decoding = Decoding(do_sample=not greedy,
                                n=1 if greedy else cfg["samples_per_group"],
                                max_new_tokens=cfg["max_new_tokens"][task])
            batch = (args.batch_greedy or batch_cfg.get("batch_greedy", 32)) if greedy else \
                (args.batch_sampled or batch_cfg.get("batch_sampled", 8))
            batch = max(1, int(batch * cfg.get("batch_scale", {}).get(task, 1)))
            check_plain_decoding(tokenizer, model, prompts[0], decoding.do_sample)
            timing = run_pass(tokenizer, model, items, prompts, decoding,
                              run_dir / f"{split}.{name}.jsonl",
                              seed=0 if greedy else int(name.removeprefix("seed")),
                              batch_prompts=batch)
            timing.update(model=args.model, split=split, name=name, device=gpu,
                          batch_prompts=batch, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
            with (run_dir / "timing.jsonl").open("a") as f:
                f.write(json.dumps(timing) + "\n")
            print(f"{split}.{name}: {timing['completions']} completions in "
                  f"{timing['seconds']:.0f}s on {gpu}", flush=True)


# ---------------------------------------------------------------- analyze


def _mean_std(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {"mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values, ddof=1)) if values.size > 1 else float("nan"),
            "by_seed": [float(v) for v in values]}


def _gate_bootstrap(top: np.ndarray, correct: np.ndarray, n: int, min_groups: int,
                    n_boot: int, seed: int) -> dict:
    """Gate and keep rate when questions (columns) are resampled."""
    q = top.shape[1]
    rng = np.random.default_rng(seed)
    gates, keeps = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, q, size=q)
        t, c = top[:, idx].ravel(), correct[:, idx].ravel()
        gate = measured_gate(reliability_curve(t, c, n), min_groups)
        gates.append(gate if gate is not None else 0)
        keeps.append(float((t >= gate).mean()) if gate else float("nan"))
    gates = np.array(gates)
    keeps = np.array(keeps)
    keeps = keeps[~np.isnan(keeps)]
    return {"gate_distribution": {str(g): float((gates == g).mean()) for g in np.unique(gates)},
            "keep_rate_ci": [float(np.percentile(keeps, 2.5)), float(np.percentile(keeps, 97.5))]
            if keeps.size else [float("nan"), float("nan")]}


def analyze_split(items: list[dict], run_dir: Path, split: str, cfg: dict) -> tuple[dict, dict]:
    """Summary numbers and per-question arrays for one question set."""
    task = SPLIT_TASK[split]
    n = cfg["samples_per_group"]
    n_boot, boot_seed = cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"]
    min_groups = cfg.get("gate_min_groups", 20)

    greedy_path = run_dir / f"{split}.greedy.jsonl"
    greedy = load_pass(greedy_path) if greedy_path.exists() else None
    seeds = [s for s in cfg["seeds"] if (run_dir / f"{split}.seed{s}.jsonl").exists()]
    sampled = {s: load_pass(run_dir / f"{split}.seed{s}.jsonl") for s in seeds}
    if greedy is None and not seeds:
        return {}, {}

    def complete(qid: str) -> bool:
        return (greedy is None or qid in greedy) and all(
            len(sampled[s].get(qid, [])) == n for s in seeds)

    kept = [it for it in items if complete(it["qid"])]
    gold = [gold_key(it["gold"], task) for it in kept]
    q = len(kept)
    out: dict = {"n_questions": q, "n_questions_in_split": len(items), "seeds": seeds,
                 "seeds_expected": list(cfg["seeds"]), "gold_unreadable": sum(g is None for g in gold)}
    arrays: dict = {"qids": np.array([it["qid"] for it in kept])}
    if q == 0:
        return out, arrays

    greedy_correct = None
    if greedy is not None:
        strict, lenient, boxed, readable, readable_len, truncated, tokens = ([] for _ in range(7))
        for it, g in zip(kept, gold):
            record = greedy[it["qid"]][0]
            key, has_box = read_answer(record["text"], task)
            key_l, _ = read_answer(record["text"], task, lenient=True)
            strict.append(key is not None and key == g)
            lenient.append(key_l is not None and key_l == g)
            boxed.append(has_box)
            readable.append(key is not None)
            readable_len.append(key_l is not None)
            truncated.append(record["truncated"])
            tokens.append(record["n_tokens"])
        greedy_correct = np.array(strict, dtype=float)
        greedy_lenient = np.array(lenient, dtype=float)
        arrays.update(greedy_correct=greedy_correct, greedy_correct_lenient=greedy_lenient)
        out["greedy"] = {
            "accuracy": float(greedy_correct.mean()),
            "accuracy_ci": bootstrap_ci(lambda i: greedy_correct[i].mean(), q, n_boot, boot_seed),
            "accuracy_lenient": float(greedy_lenient.mean()),
            "no_box": float(1 - np.mean(boxed)),
            "unreadable": float(1 - np.mean(readable)),
            "unreadable_lenient": float(1 - np.mean(readable_len)),
            "truncated": float(np.mean(truncated)),
            "mean_tokens": float(np.mean(tokens)),
            "p90_tokens": float(np.percentile(tokens, 90)),
        }
        rerun_path = run_dir / f"{split}.greedy_rerun.jsonl"
        if rerun_path.exists():
            rerun = load_pass(rerun_path)
            common = [it["qid"] for it in kept if it["qid"] in rerun]
            same = [rerun[qid][0]["text"] == greedy[qid][0]["text"] for qid in common]
            out["greedy"]["rerun_identical"] = {"n": len(same),
                                                "share": float(np.mean(same)) if same else None}

    if not seeds:
        return out, arrays

    fields = ["maj_correct", "maj_expected", "maj_lenient", "top_count", "tie", "n_distinct",
              "n_distinct_singleton", "n_readable", "n_correct", "n_wrong_readable",
              "n_distinct_wrong", "top_wrong_count", "signals_differ", "boxed", "truncated",
              "tokens"]
    A = {f: np.zeros((len(seeds), q)) for f in fields}
    for si, s in enumerate(seeds):
        tie_rng = np.random.default_rng([boot_seed, s])
        for qi, (it, g) in enumerate(zip(kept, gold)):
            records = sampled[s][it["qid"]]
            read = [read_answer(r["text"], task) for r in records]
            keys = [key for key, _ in read]
            st = group_stats(keys, tie_rng, gold=g)
            keys_l = [read_answer(r["text"], task, lenient=True)[0] for r in records]
            st_l = group_stats(keys_l, tie_rng, gold=g)
            A["maj_correct"][si, qi] = st["majority"] is not None and st["majority"] == g
            A["maj_expected"][si, qi] = st["majority_expected"]
            A["maj_lenient"][si, qi] = st_l["majority_expected"]
            for f in ("top_count", "tie", "n_distinct", "n_distinct_singleton", "n_readable",
                      "n_correct", "n_wrong_readable", "n_distinct_wrong", "top_wrong_count",
                      "signals_differ"):
                A[f][si, qi] = st[f]
            A["boxed"][si, qi] = np.mean([b for _, b in read])
            A["truncated"][si, qi] = np.mean([r["truncated"] for r in records])
            A["tokens"][si, qi] = np.mean([r["n_tokens"] for r in records])
    top = A["top_count"].astype(int)
    maj = A["maj_correct"].astype(bool)
    sample_acc = A["n_correct"] / n
    arrays.update(maj_expected=A["maj_expected"], maj_correct=A["maj_correct"],
                  maj_lenient=A["maj_lenient"], top_count=top, sample_correct=sample_acc, tie=A["tie"],
                  n_distinct=A["n_distinct"], n_distinct_singleton=A["n_distinct_singleton"])

    def mean_auroc(idx: np.ndarray) -> float:
        values = [auroc(top[si, idx], maj[si, idx]) for si in range(len(seeds))]
        return float(np.nanmean(values)) if not np.all(np.isnan(values)) else float("nan")

    all_readable = A["n_readable"] == n
    wrong2 = A["n_wrong_readable"] >= 2
    curve = reliability_curve(top.ravel(), maj.ravel(), n)
    gate = measured_gate(curve, min_groups)
    shuffle_rng = np.random.default_rng([boot_seed, 99])
    out["sampled"] = {
        "majority_accuracy": _mean_std(A["maj_expected"].mean(axis=1)),
        "majority_accuracy_ci": bootstrap_ci(lambda i: A["maj_expected"][:, i].mean(), q, n_boot,
                                             boot_seed),
        "majority_accuracy_random_tiebreak": float(A["maj_correct"].mean()),
        "majority_accuracy_lenient": float(A["maj_lenient"].mean()),
        "sample_accuracy": float(sample_acc.mean()),
        "any_correct": float((A["n_correct"] > 0).mean()),
        "distinct_answers": _mean_std(A["n_distinct"].mean(axis=1)),
        "distinct_answers_ci": bootstrap_ci(lambda i: A["n_distinct"][:, i].mean(), q, n_boot,
                                            boot_seed),
        "distinct_answers_unreadable_as_own": _mean_std(A["n_distinct_singleton"].mean(axis=1)),
        "distinct_answers_unreadable_as_own_ci": bootstrap_ci(
            lambda i: A["n_distinct_singleton"][:, i].mean(), q, n_boot, boot_seed),
        "distinct_answers_all_readable_groups": {
            "mean": float(A["n_distinct"][all_readable].mean()) if all_readable.any() else None,
            "share_of_groups": float(all_readable.mean())},
        "distinct_per_readable_answer": float(np.nanmean(
            np.where(A["n_readable"] > 0, A["n_distinct"] / np.maximum(A["n_readable"], 1),
                     np.nan))),
        "distinct_wrong_per_wrong_answer": float(
            (A["n_distinct_wrong"][wrong2] / A["n_wrong_readable"][wrong2]).mean())
        if wrong2.any() else None,
        "top_wrong_share": float((A["top_wrong_count"][wrong2] / A["n_wrong_readable"][wrong2])
                                 .mean()) if wrong2.any() else None,
        "groups_with_2plus_wrong": float(wrong2.mean()),
        "unreadable_per_group": float((n - A["n_readable"]).mean()),
        "unreadable_rate": float(1 - A["n_readable"].mean() / n),
        "no_box": float(1 - A["boxed"].mean()),
        "top_share": float(top.mean() / n),
        "tie_rate": float(A["tie"].mean()),
        "three_or_more_or_tie": float(((A["n_distinct"] >= 3) | A["tie"].astype(bool)).mean()),
        "signals_differ": float(A["signals_differ"].mean()),
        "auroc": _mean_std([auroc(top[si], maj[si]) for si in range(len(seeds))]),
        "auroc_ci": bootstrap_ci(mean_auroc, q, n_boot, boot_seed),
        "auroc_shuffled_labels": float(np.mean(
            [auroc(top[si], shuffle_rng.permutation(maj[si])) for si in range(len(seeds))])),
        "majority_correct_groups": float(maj.sum(axis=1).mean()),
        "majority_wrong_groups": float((~maj).sum(axis=1).mean()),
        "truncated": float(A["truncated"].mean()),
        "mean_tokens": float(A["tokens"].mean()),
        "reliability_curve": curve,
        "gate": gate,
        "gate_keep_rate": float((top >= gate).mean()) if gate else float("nan"),
        "gate_bootstrap": _gate_bootstrap(top, maj, n, min_groups, min(n_boot, 500), boot_seed),
    }
    if greedy_correct is not None:
        gaps = A["maj_expected"].mean(axis=1) - greedy_correct.mean()
        out["headroom"] = _mean_std(gaps)
        out["headroom"]["positive_seeds"] = int((gaps > 0).sum())
        out["headroom_ci"] = bootstrap_ci(
            lambda i: A["maj_expected"][:, i].mean() - greedy_correct[i].mean(), q, n_boot,
            boot_seed)
        out["headroom_lenient"] = float(A["maj_lenient"].mean() - greedy_lenient.mean())
        out["vote_gain"] = _mean_std(A["maj_expected"].mean(axis=1) - sample_acc.mean(axis=1))
        out["vote_gain_ci"] = bootstrap_ci(
            lambda i: A["maj_expected"][:, i].mean() - sample_acc[:, i].mean(), q, n_boot,
            boot_seed)
    return out, arrays


def throughput(run_dir: Path) -> dict:
    path = run_dir / "timing.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.open()]
    rows = [r for r in rows if r["completions"]]
    total = {}
    for kind in ("greedy", "sampled"):
        sel = [r for r in rows if r["name"].startswith("greedy") == (kind == "greedy")]
        seconds = sum(r["seconds"] for r in sel)
        if seconds:
            total[kind] = {"completions_per_hour": sum(r["completions"] for r in sel) / seconds
                           * 3600,
                           "tokens_per_second": sum(r["tokens"] for r in sel) / seconds,
                           "hours": seconds / 3600,
                           "devices": sorted({r["device"] for r in sel})}
    return total


def cmd_analyze(args, cfg) -> None:
    run_dir = Path(args.out) / slug(args.model)
    summary = {"model": args.model, "group_size": cfg["samples_per_group"], "splits": {},
               "throughput": throughput(run_dir)}
    for split in args.splits or cfg["splits"] + ["gsm8k_dev", "math_dev"]:
        try:
            items = load_split(split, args.data)
        except FileNotFoundError:
            continue
        result, arrays = analyze_split(items, run_dir, split, cfg)
        if result:
            summary["splits"][split] = result
            np.savez_compressed(run_dir / f"{split}.per_question.npz", **arrays)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print_model(summary)


# ---------------------------------------------------------------- report


def _pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def _ci(ci, scale: float = 100, digits: int = 1) -> str:
    return f"[{scale * ci[0]:.{digits}f}, {scale * ci[1]:.{digits}f}]"


def print_model(summary: dict) -> None:
    n = summary.get("group_size", 8)
    print(f"\n## {summary['model']}")
    for split, r in summary["splits"].items():
        missing = (r["n_questions"] < r["n_questions_in_split"]
                   or r["seeds"] != r.get("seeds_expected", r["seeds"]))
        print(f"\n### {split} ({r['n_questions']} of {r['n_questions_in_split']} questions, "
              f"seeds {r['seeds']}){'  ** INCOMPLETE **' if missing else ''}")
        if "greedy" in r:
            g = r["greedy"]
            print(f"greedy accuracy {_pct(g['accuracy'])} {_ci(g['accuracy_ci'])}; lenient "
                  f"{_pct(g['accuracy_lenient'])}; unreadable {_pct(g['unreadable'])} (no box "
                  f"{_pct(g['no_box'])}); cut off {_pct(g['truncated'])}; tokens mean "
                  f"{g['mean_tokens']:.0f}, p90 {g['p90_tokens']:.0f}")
            if "rerun_identical" in g:
                print(f"greedy rerun identical: {_pct(g['rerun_identical']['share'])} of "
                      f"{g['rerun_identical']['n']}")
        if "sampled" in r:
            s = r["sampled"]
            m, a = s["majority_accuracy"], s["auroc"]
            print(f"majority-of-{n} accuracy {_pct(m['mean'])} ± {_pct(m['std'])} "
                  f"{_ci(s['majority_accuracy_ci'])} (lenient {_pct(s['majority_accuracy_lenient'])});"
                  f" single-sample {_pct(s['sample_accuracy'])}; any-of-{n} correct "
                  f"{_pct(s['any_correct'])}")
            if "headroom" in r:
                h, v = r["headroom"], r["vote_gain"]
                print(f"headroom {100 * h['mean']:+.1f} ± {_pct(h['std'])} points "
                      f"{_ci(r['headroom_ci'])}, positive in {h['positive_seeds']} of "
                      f"{len(r['seeds'])} seeds; lenient {100 * r['headroom_lenient']:+.1f}; "
                      f"vote gain {100 * v['mean']:+.1f} {_ci(r['vote_gain_ci'])}")
            d, d1 = s["distinct_answers"], s["distinct_answers_unreadable_as_own"]
            ar = s["distinct_answers_all_readable_groups"]
            ar_mean = "n/a" if ar["mean"] is None else f"{ar['mean']:.2f}"
            print(f"distinct answers: readable only {d['mean']:.2f} "
                  f"{_ci(s['distinct_answers_ci'], 1, 2)}; unreadable as own {d1['mean']:.2f} "
                  f"{_ci(s['distinct_answers_unreadable_as_own_ci'], 1, 2)}; all-readable groups "
                  f"{ar_mean} ({_pct(ar['share_of_groups'])} of groups); per readable answer "
                  f"{s['distinct_per_readable_answer']:.2f}")
            print(f"wrong answers (groups with 2+ wrong, {_pct(s['groups_with_2plus_wrong'])}): "
                  f"distinct per wrong {s['distinct_wrong_per_wrong_answer'] or float('nan'):.2f}, "
                  f"top wrong share {_pct(s['top_wrong_share'])}")
            print(f"top share {_pct(s['top_share'])}; ties {_pct(s['tie_rate'])}; reward signals "
                  f"differ {_pct(s['signals_differ'])}; unreadable {_pct(s['unreadable_rate'])} "
                  f"(no box {_pct(s['no_box'])}); cut off {_pct(s['truncated'])}; tokens "
                  f"{s['mean_tokens']:.0f}")
            print(f"agreement AUROC {a['mean']:.3f} ± {a['std']:.3f} "
                  f"{_ci(s['auroc_ci'], 1, 3)}; shuffled labels "
                  f"{s['auroc_shuffled_labels']:.3f}; majority right / wrong groups "
                  f"{s['majority_correct_groups']:.0f} / {s['majority_wrong_groups']:.0f}")
            curve = ", ".join(f"{row['top_count']}/{n}: {_pct(row['accuracy'])} (n={row['n']})"
                              for row in s["reliability_curve"])
            print(f"top count -> majority correct: {curve}")
            gb = s["gate_bootstrap"]
            print(f"gate {s['gate']} of {n}, keeps {_pct(s['gate_keep_rate'])} "
                  f"{_ci(gb['keep_rate_ci'])}; bootstrap gate distribution "
                  f"{gb['gate_distribution']}")
    for kind, t in summary.get("throughput", {}).items():
        print(f"\n{kind}: {t['completions_per_hour']:.0f} completions per hour, "
              f"{t['tokens_per_second']:.0f} tokens/s, {t['hours']:.2f} h on {t['devices']}")


def _load_arrays(out: Path, model: str, split: str) -> dict | None:
    path = out / slug(model) / f"{split}.per_question.npz"
    return dict(np.load(path)) if path.exists() else None


def _paired(a: dict, b: dict, cfg: dict) -> dict:
    """Paired bootstrap over shared questions: headroom and AUROC, model a minus model b."""
    common, ia, ib = np.intersect1d(a["qids"], b["qids"], return_indices=True)
    if not len(common) or "maj_expected" not in a or "greedy_correct" not in a:
        return {}
    ha = a["maj_expected"][:, ia].mean(axis=0) - a["greedy_correct"][ia]
    hb = b["maj_expected"][:, ib].mean(axis=0) - b["greedy_correct"][ib]

    def auc(arr, idx):
        top, maj = arr["top_count"], arr["maj_correct"].astype(bool)
        return np.nanmean([auroc(top[s, idx], maj[s, idx]) for s in range(top.shape[0])])

    n_boot, seed = cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"]
    return {"n": len(common),
            "headroom_diff": float(ha.mean() - hb.mean()),
            "headroom_diff_ci": bootstrap_ci(lambda i: ha[i].mean() - hb[i].mean(), len(common),
                                             n_boot, seed),
            "auroc_diff": float(auc(a, ia) - auc(b, ib)),
            "auroc_diff_ci": bootstrap_ci(lambda i: auc(a, ia[i]) - auc(b, ib[i]), len(common),
                                          min(n_boot, 500), seed)}


def cmd_report(args, cfg) -> None:
    out = Path(args.out)
    summaries = [json.loads(p.read_text()) for p in sorted(out.glob("*/summary.json"))]
    for summary in summaries:
        print_model(summary)
    have = {s["model"] for s in summaries}
    absent = [m for m in cfg["models"] if m not in have]
    if absent:
        print(f"\n** models with no results: {absent}")

    split = args.split
    rows = {s["model"]: s["splits"][split] for s in summaries
            if split in s["splits"] and "greedy" in s["splits"][split]}
    if not rows:
        return
    print(f"\n## Checks on {split}")
    for model, r in rows.items():
        g, s = r["greedy"], r.get("sampled", {})
        ok = g["unreadable"] <= 0.05 and g["truncated"] <= 0.02
        print(f"{model}: greedy unreadable {_pct(g['unreadable'])}, cut off {_pct(g['truncated'])}"
              f" -> {'ok' if ok else 'FAIL'}; sampled unreadable {_pct(s.get('unreadable_rate'))},"
              f" cut off {_pct(s.get('truncated'))}")
    in_range = [m for m, r in rows.items() if 0.10 <= r["greedy"]["accuracy"] <= 0.90]
    print(f"greedy accuracy between 10% and 90%: {len(in_range)} of {len(rows)} models")
    with_auc = {m: r for m, r in rows.items() if "sampled" in r}
    if len(with_auc) >= 2:
        aucs = np.array([r["sampled"]["auroc"]["mean"] for r in with_auc.values()])
        accs = np.array([r["greedy"]["accuracy"] for r in with_auc.values()])
        rho = spearmanr(aucs, accs).statistic
        print(f"agreement AUROC spread (best minus worst): {aucs.max() - aucs.min():.3f}; "
              f"rank correlation of AUROC with greedy accuracy across models: {rho:.2f}")
    arrays = {m: _load_arrays(out, m, split) for m in rows}
    models = list(rows)
    print("\npaired differences (row minus column model), shared questions:")
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            if arrays[a] is None or arrays[b] is None:
                continue
            d = _paired(arrays[a], arrays[b], cfg)
            if d:
                print(f"{slug(a)} - {slug(b)}: headroom {100 * d['headroom_diff']:+.1f} "
                      f"{_ci(d['headroom_diff_ci'])}; AUROC {d['auroc_diff']:+.3f} "
                      f"{_ci(d['auroc_diff_ci'], 1, 3)} (n={d['n']})")
    for summary in summaries:
        sampled = summary["splits"].get("gsm8k_calib", {}).get("sampled")
        if sampled:
            print(f"{summary['model']} (calibration split): reward signals differ "
                  f"{_pct(sampled['signals_differ'])}; gate {sampled['gate']} of 8 keeps "
                  f"{_pct(sampled['gate_keep_rate'])} "
                  f"{_ci(sampled['gate_bootstrap']['keep_rate_ci'])}")


# ---------------------------------------------------------------- dump


def _needs_audit(text: str, task: str) -> bool:
    """Completions whose reading is not obvious: a non-plain boxed answer, or (GSM8K)
    a strict reading that differs from the last number in the text."""
    boxed = extract_boxed(text)
    if boxed is None:
        return True
    if task == "gsm8k":
        strict, _ = read_answer(text, task)
        return not re.fullmatch(r"-?[\d,]*\.?\d+", boxed.strip()) or \
            strict != number_key(extract_last_number(text))
    return not re.fullmatch(r"-?[\d,]*\.?\d+", boxed.strip())


def cmd_dump(args, cfg) -> None:
    """Write completions for a hand check.

    Default: a random sample. --audit: every completion whose reading is not obvious.
    --blind: the check file shows only the text; the reading, gold and correctness go to
    a separate key file, so the checker records their own reading first.
    """
    run_dir = Path(args.out) / slug(args.model)
    task = SPLIT_TASK[args.split]
    items = {it["qid"]: it for it in load_split(args.split, args.data)}
    records = [r for records in load_pass(run_dir / f"{args.split}.{args.name}.jsonl").values()
               for r in records]
    if args.audit:
        records = [r for r in records if _needs_audit(r["text"], task)]
        chosen = range(len(records))
    else:
        rng = np.random.default_rng(args.seed)
        chosen = sorted(rng.choice(len(records), size=min(args.n, len(records)), replace=False))
    check, key = [], []
    for k, i in enumerate(chosen):
        r = records[i]
        read, has_box = read_answer(r["text"], task)
        gold = gold_key(items[r["qid"]]["gold"], task)
        verdict = (f"read: {read!r} | boxed: {has_box} | gold: {gold!r} | "
                   f"correct: {read is not None and read == gold} | truncated: {r['truncated']}")
        body = f"...{r['text'][-args.tail:]}\n"
        if args.blind:
            check.append(f"### item {k}\nyour reading: \n\n{body}")
            key.append(f"item {k}: {r['qid']} sample {r['sample']} | {verdict}")
        else:
            check.append(f"### {r['qid']} sample {r['sample']}\n{verdict}\n\n{body}")
    kind = "audit" if args.audit else "check"
    path = run_dir / f"{kind}.{args.split}.{args.name}.md"
    path.write_text("\n".join(check))
    print(f"{path} ({len(check)} completions)")
    if args.blind:
        key_path = run_dir / f"{kind}.{args.split}.{args.name}.key.txt"
        key_path.write_text("\n".join(key) + "\n")
        print(key_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/step0.yaml")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="runs/step0")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate")
    gen.add_argument("--model", required=True)
    gen.add_argument("--splits", nargs="+")
    gen.add_argument("--passes", nargs="+")
    gen.add_argument("--limit", type=int)
    gen.add_argument("--batch-greedy", type=int)
    gen.add_argument("--batch-sampled", type=int)

    ana = sub.add_parser("analyze")
    ana.add_argument("--model", required=True)
    ana.add_argument("--splits", nargs="+")

    rep = sub.add_parser("report")
    rep.add_argument("--split", default="gsm8k_test")

    dump = sub.add_parser("dump")
    dump.add_argument("--model", required=True)
    dump.add_argument("--split", required=True)
    dump.add_argument("--name", default="greedy")
    dump.add_argument("--n", type=int, default=50)
    dump.add_argument("--seed", type=int, default=0)
    dump.add_argument("--tail", type=int, default=400)
    dump.add_argument("--audit", action="store_true")
    dump.add_argument("--blind", action="store_true")

    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    {"generate": cmd_generate, "analyze": cmd_analyze, "report": cmd_report,
     "dump": cmd_dump}[args.command](args, cfg)


if __name__ == "__main__":
    main()
