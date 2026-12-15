"""Check the fixed decisions against the unrounded outputs. Add descriptive audit diagnostics."""

import csv
import re
from collections import defaultdict

from evidence import (
    GPU_HOURS,
    MODEL,
    OUT,
    RL,
    dump,
    lines,
    load,
    np,
    sha,
    stats,
    table,
)

from introspect.tasks import read_key


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def select(rows, **match):
    found = [r for r in rows if all(r[k] == v for k, v in match.items())]
    assert len(found) == 1, match
    return found[0]


def decision(rows, positive=True, every=True):
    def ok(r):
        bounds = ("t_low", "q_low", "cross_low") if positive else ("t_high", "q_high", "cross_high")
        sign = 1 if positive else -1
        extreme = "min_seed" if positive else "max_seed"
        return (not every or sign * float(r[extreme]) > 0) and all(sign * float(r[k]) > 0 for k in bounds)

    if all(map(ok, rows)):
        return "held"
    if any(float(r["mean"]) * (1 if positive else -1) <= 0 for r in rows):
        return "failed"
    return "inconclusive"


def tests():
    g = read("greedy.csv")
    part = read("partition.csv")
    uni = read("unanimity.csv")
    interaction = read("scale.csv")
    binary = ["arcyn", "arc2"]
    h1 = [
        select(g, task=t, evaluator="train_eval", reader=r, left=a, right="vote")
        for t in binary
        for r in ("strict", "loose")
        for a in ("gold", "base")
    ]
    h2 = [
        select(uni, task="arc2", left="vote", right=a, metric="wrong_unanimous") for a in ("base", "gold")
    ]
    h3 = [
        select(g, task="arc2", evaluator="train_eval", reader="strict", left="gold", right="base"),
        select(part, task="arc2", reader="strict", term="difference"),
    ]
    h4 = [select(interaction, reader=r, population="all") for r in ("strict", "loose")]
    for row in h1 + h2 + h3 + h4:
        assert int(row["n"]) == 5
    assert all(np.isclose(float(r["left_acc"]) - float(r["right_acc"]), float(r["mean"])) for r in g)
    outcomes = {
        "H1": decision(h1),
        "verification_10pp": float(h1[0]["mean"]) >= 0.10,
        "H2": decision(h2),
        "H3": decision(h3, every=False),
        "H4": decision(h4, positive=False, every=False),
        "gpu_hours": GPU_HOURS,
        "remaining_gpu_hours": "not found",
        "inputs": {
            f: sha(OUT / f)
            for f in ("greedy.csv", "partition.csv", "unanimity.csv", "unanimity_by_seed.csv", "scale.csv")
        },
    }
    dump("outcomes.json", outcomes)
    groups = defaultdict(list)
    for r in read("unanimity_by_seed.csv"):
        groups[r["task"], r["arm"]].append(r)
    summary = []
    for (task, arm), rows in sorted(groups.items()):
        if arm == "base":
            assert len({r["event"] for r in rows}) == 1
            rows = rows[:1]
        for field in ("coverage", "event", "error_if_unanimous", "unanimous_if_error"):
            summary.append(dict(task=task, arm=arm, metric=field, **stats([float(r[field]) for r in rows])))
    table("error_rates.csv", summary)


def calibration():
    # Diagnostic only. Treat agreement as a literal probability forecast at its natural levels.
    reliability = []
    checks = []
    for r in read("sampling.csv"):
        raw = r["raw"]
        if r["source"] not in ("post", "E4") or (r["source"] == "E4" and MODEL not in raw):
            continue
        if "/base-" in raw:
            continue
        records = load(raw.replace(".jsonl", ".per_question.json"))
        score = np.array([x["agreement"] for x in records])
        labels = np.array([x["majority_correct"] for x in records])
        ece = 0.0
        for level in np.unique(score):
            subset = labels[score == level]
            ece += len(subset) / len(score) * abs(level - subset.mean())
            reliability.append(dict(raw=raw, share=level, n=len(subset), accuracy=subset.mean()))
        checks.append(
            dict(
                raw=raw,
                task=r["task"],
                arm="base" if r["source"] == "E4" else raw.split("/")[-3].split("-")[1],
                ece=ece,
            )
        )
    table("reliability.csv", reliability)
    table("calibration.csv", checks)
    groups = defaultdict(list)
    for r in checks:
        groups[r["task"], r["arm"]].append(r["ece"])
    table("calibration_arms.csv", [dict(task=t, arm=a, **stats(v)) for (t, a), v in sorted(groups.items())])


def boxes():
    counts = []
    for d in sorted(RL.glob("arcyn-*-s*")):
        if not d.is_dir():
            continue
        rows = lines(d / "eval_final.jsonl")
        multi = conflict = 0
        for row in rows:
            # Apply the existing parser starting at each box, stopping before any following box.
            starts = [m.start() for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", row["text"])]
            if len(starts) > 1:
                multi += 1
                keys = {read_key(row["text"][i:j], "arcyn") for i, j in zip(starts, starts[1:] + [None])}
                conflict += len(keys - {None}) > 1
        counts.append(dict(path=str(d), multiple=multi, conflicting_readable_keys=conflict))
    table("boxes.csv", counts)


if __name__ == "__main__":
    tests()
    calibration()
    boxes()
