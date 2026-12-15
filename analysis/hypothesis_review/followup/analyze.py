"""Paired ARC follow-up analyses. CPU reads only. Invoke at repository root with python -B."""
import csv
import json
from prepare import HERE, recorded, pending, plan, compare_job, check_inputs
from evidence import RL, GPU_HOURS, NBOOT, RNG, effect, stats, top, np, index, lines, OUT
from tests_review import questions, scored, estimate, read_key


def write(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verification():
    items, retained = questions("arcyn")
    results, comparisons = [], {}
    available = list(recorded)
    for s in pending:
        d = HERE / f"runs/arcyn-format-s{s}"
        if d.exists():
            if not (d / "eval_final.jsonl").is_file():
                raise ValueError(f"Control not complete: {d}")
            available.append(s)
    matrices = {}
    for s in available:
        expected = plan(s)
        keys = {}
        for arm in ("vote", "format"):
            folder = RL if s in recorded or arm == "vote" else HERE / "runs"
            run = folder / f"arcyn-{arm}-s{s}"
            start = compare_job(run, arm, s, expected)
            if arm == "vote":
                first = start
            else:
                assert first == start
            rows = index(lines(run / "eval_final.jsonl"))
            assert rows.keys() == items.keys()
            parsed = {q: read_key(rows[q]["text"], "arcyn") for q in items}
            assert all(rows[q]["key"] == parsed[q] and rows[q]["correct"] ==
                       (parsed[q] == items[q]["gold"]) for q in items)
            keys[arm] = parsed
        for name, qids in [("retained", retained), ("original", list(items))]:
            detail = dict(cohort=name, n_questions=len(qids), seed=s)
            acc, share = {}, {}
            for arm, ks in keys.items():
                acc[arm] = np.array([int(ks[q] == items[q]["gold"]) for q in qids])
                key, share[arm] = top([ks[q] for q in qids])
                detail[f"{arm}_correct"] = int(acc[arm].sum())
                detail[f"{arm}_accuracy"] = acc[arm].mean()
                detail[f"{arm}_key"] = key
                detail[f"{arm}_share"] = share[arm]
            gap = acc["format"] - acc["vote"]
            concentration = share["vote"] - share["format"]
            results.append(dict(**detail, format_minus_vote_accuracy=gap.mean(),
                                vote_minus_format_share=concentration))
            matrices[name, s] = (gap, concentration)
    groups = {"historical": recorded}
    complete = len(available) == len(recorded + pending)
    if complete:
        groups.update(additional=pending, combined=recorded + pending)
    for name in ("retained", "original"):
        comparisons[name] = {}
        for label, seeds in groups.items():
            gains, gaps = zip(*(matrices[name, s] for s in seeds))
            comparisons[name][label] = dict(seeds=seeds, format_minus_vote_accuracy=effect(gains),
                                             vote_minus_format_share=stats(gaps))
    verdict = "inconclusive"
    if complete:
        pooled = comparisons["retained"]["combined"]
        acc, share = pooled["format_minus_vote_accuracy"], pooled["vote_minus_format_share"]
        if min(acc["t_low"], acc["q_low"], share["t_low"]) > 0:
            verdict = "held"
        elif max(acc["t_high"], acc["q_high"]) < 0 or share["t_high"] < 0:
            verdict = "failed"
    return results, dict(verdict=verdict, missing=[s for s in pending if s not in available],
                         comparisons=comparisons)


def retention():
    with (OUT / "greedy.csv").open() as f:
        reference = {(r["task"], r["reader"], r["left"], r["right"]): float(r["mean"])
                     for r in csv.DictReader(f) if r["evaluator"] == "train_eval"}
    rows, results = [], {}
    for task in ("arcyn", "arc2"):
        items, qids = questions(task)
        base = scored(RL / f"base-{task}/eval_base.jsonl", items, qids, task)
        for arm in ("vote", "gold"):
            seeds = recorded + pending
            runs = [scored(RL / f"{task}-{arm}-s{s}/eval_final.jsonl", items, qids, task)
                    for s in seeds]
            for reader in ("strict", "loose"):
                baseline, readable = base[reader]
                correct, parsed = (np.stack(v) for v in zip(*(r[reader] for r in runs)))
                diff = baseline - correct
                ref = (reference[task, reader, "base", "vote"] if arm == "vote"
                       else -reference[task, reader, "gold", "base"])
                assert abs(diff.mean() - ref) < 1e-12
                x = diff[:, readable]
                assert readable.any() and (baseline[~readable] == 0).all()
                for i, s in enumerate(seeds):
                    lost = int((x[i] == 1).sum())
                    recovered = int((x[i] == -1).sum())
                    assert lost - recovered == x[i].sum()
                    rows.append(dict(task=task, arm=arm, seed=s, reader=reader,
                                     n_base_readable=int(readable.sum()), base_right=int(baseline.sum()),
                                     trained_right=int(correct[i, readable].sum()), lost=lost,
                                     corrected=recovered, lost_to_unreadable=int(
                                         ((x[i] == 1) & ~parsed[i, readable]).sum()),
                                     base_minus_trained=x[i].mean()))
                results[f"{task}_{reader}_{arm}"] = dict(
                    questions=int(readable.sum()), base_accuracy=baseline[readable].mean(),
                    trained_accuracy=correct[:, readable].mean(), **estimate(x))
    tests = [r for k, r in results.items() if k.endswith("_vote")]
    held = all(min(r[k] for k in ("min_seed", "t_low", "q_low", "cross_low")) > 0 for r in tests)
    failed = any(r["mean"] <= 0 for k, r in results.items() if k.endswith("strict_vote"))
    return rows, dict(verdict="held" if held else ("failed" if failed else "inconclusive"),
                      base_minus_trained=results)


if __name__ == "__main__":
    check_inputs()
    controls, control = verification()
    transitions, keep = retention()
    write("controls.csv", controls)
    write("transitions.csv", transitions)
    summary = dict(gpu_hours=GPU_HOURS, bootstrap_draws=NBOOT, question_seed=RNG,
                   verification=control, retention=keep)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False,
                                                   default=lambda x: x.item()) + "\n")
    print("Control:", control["verdict"], "missing seeds", control["missing"])
    print("Retention:", keep["verdict"])
