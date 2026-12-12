"""Frozen review analyses. Run with -B from root, one subcommand for each selected spec."""

import re
import sys
from collections import defaultdict

from evidence import (
    MODEL,
    NBOOT,
    RL,
    RNG,
    S1,
    TASKS,
    Counter,
    D,
    R,
    index,
    lines,
    load,
    np,
    sha,
    stats,
    table,
)
from loose_reader import read_key_loose

from introspect.tasks import read_key

assert (
    sha("scripts/loose_reader.py")
    == load(R / "agreement_sweep_v1_loose/provenance.json")["loose_reader_sha256"]
)
SCHEDULE = load("configs/arc_formats_sweep.json")
SEEDS = SCHEDULE["sampling_seeds"]
ALT = {"arc4": "arc", "arc2": "arc", "arcyn": "yesno"}
LEGAL = {"arc4": list("ABCD"), "arc2": list("AB"), "arcyn": ["yes", "no"]}


def questions(task):
    items = index(lines(D / f"{task}_eval.jsonl"))
    skip = load("analysis/hypothesis_review/exposure.json")[task]["eval_ids"]
    assert len(skip) == 1 and skip[0] in items
    return items, [q for q in items if q not in skip]


def question_draws(n):
    return np.random.default_rng(RNG).integers(n, size=(NBOOT, n))


def intervals(point, boot):
    # boot[b,i] measures seed i on the same resampled source questions in draw b.
    assert np.isfinite(boot).all() and np.isfinite(point).all()
    q = np.percentile(boot.mean(1), [2.5, 97.5])
    ix = seed_draws(boot.shape)
    joint = np.percentile(np.take_along_axis(boot, ix, 1).mean(1), [2.5, 97.5])
    return dict(
        **stats(point),
        q_low=q[0],
        q_high=q[1],
        cross_low=joint[0],
        cross_high=joint[1],
        min_seed=point.min(),
        max_seed=point.max(),
        positive=int((point > 0).sum()),
        values=" ".join(f"{v:.8f}" for v in point),
    )


def seed_draws(shape):
    # Separate random stream for seed draws. Keep identical seed draws across all contrasts.
    rng = np.random.default_rng([RNG, 1])
    return rng.integers(shape[1], size=shape)


def estimate(matrix):
    x = np.asarray(matrix, float)
    assert x.ndim == 2
    ix = question_draws(x.shape[1])
    return intervals(x.mean(1), x[:, ix].mean(2).T)


def scored(path, items, qids, task):
    rows = index(lines(path))
    assert rows.keys() == items.keys()
    strict = [read_key(rows[q]["text"], task) for q in qids]
    if "key" in rows[qids[0]]:
        assert strict == [rows[q]["key"] for q in qids]
    keys = dict(
        strict=strict,
        loose=[read_key_loose(rows[q]["text"], ALT[task]) for q in qids],
        offered=[k if k in LEGAL[task] else None for k in strict],
        single_box=[
            k if len(re.findall(r"\\(?:boxed|fbox)\s*\{", rows[q]["text"])) <= 1 else None
            for q, k in zip(qids, strict)
        ],
    )
    return {
        label: (
            np.array([k == items[q]["gold"] for q, k in zip(qids, ks)], float),
            np.array([k is not None for k in ks]),
        )
        for label, ks in keys.items()
    }


def greedy():
    rows, partitions = [], []
    for task in TASKS:
        items, qids = questions(task)
        for path in ("train_eval", "sweep_post"):
            base_path = (
                RL / f"base-{task}/eval_base.jsonl"
                if path == "train_eval"
                else S1 / MODEL / task / "greedy.jsonl"
            )
            base = scored(base_path, items, qids, task)
            seeds = SEEDS[:2] if path == "sweep_post" and task == "arcyn" else SEEDS
            arms = ["gold", "vote"] + (["mix4"] if task == "arc4" else [])
            runs = {
                arm: [
                    scored(
                        RL
                        / f"{task}-{arm}-s{s}"
                        / ("eval_final.jsonl" if path == "train_eval" else "post/greedy.jsonl"),
                        items,
                        qids,
                        task,
                    )
                    for s in seeds
                ]
                for arm in arms
            }
            for reader, (base_acc, readable) in base.items():
                info = dict(task=task, evaluator=path, reader=reader, questions=len(qids))
                a = {arm: np.stack([r[reader][0] for r in rr]) for arm, rr in runs.items()}
                a["base"] = np.broadcast_to(base_acc, a["gold"].shape)
                pairs = [("gold", "vote"), ("base", "vote"), ("gold", "base")]
                if task == "arc4":
                    pairs.extend([("mix4", "vote"), ("gold", "mix4")])
                for left, right in pairs:
                    rows.append(
                        dict(
                            **info,
                            left=left,
                            right=right,
                            left_acc=a[left].mean(),
                            right_acc=a[right].mean(),
                            **estimate(a[left] - a[right]),
                        )
                    )
                if path == "train_eval":
                    diff = a["gold"] - a["base"]
                    un = diff * (~readable)
                    rd = diff * readable
                    assert np.array_equal(un + rd, diff)
                    for label, arr in (("unreadable", un), ("readable", rd), ("difference", un - rd)):
                        partitions.append(
                            dict(
                                **info,
                                unreadable_n=(~readable).sum(),
                                term=label,
                                gain_if_unreadable=diff[:, ~readable].mean()
                                if (~readable).any()
                                else "not found",
                                gain_if_readable=diff[:, readable].mean(),
                                **estimate(arr),
                            )
                        )
    table("greedy.csv", rows)
    table("partition.csv", partitions)


def sampled(path, items, qids):
    a = index(load(path))
    assert list(a) == list(items)
    meta = load(str(path).replace(".per_question.json", ".meta.json"))
    assert meta["seed"] == 0 and meta["decoding"]["n"] == 8
    return (
        np.array([round(a[q]["agreement"] * 8) for q in qids]),
        np.array([int(a[q]["majority_correct"]) for q in qids]),
    )


def paired_auc(x, y, ix, keep=None):
    # Pair concordance for a score with 9 possible values. Avoid treating samples as items.
    idx = (x + 9 * y)[ix] + 18 * np.arange(len(ix))[:, None]
    used = idx.ravel() if keep is None else idx[keep[ix]]
    h = np.bincount(used, minlength=len(ix) * 18).reshape(len(ix), 18)
    neg, pos = h[:, :9], h[:, 9:]
    denom = neg.sum(1) * pos.sum(1)
    assert np.all(denom > 0)
    return ((neg.cumsum(1) - neg * 0.5) * pos).sum(1) / denom


def auc_vector(pair, ix):
    x, y = pair
    return paired_auc(x, y, np.vstack([np.arange(len(x)), ix]))


def unanimity():
    results, details = [], []
    for task in TASKS:
        items, qids = questions(task)
        base = sampled(S1 / MODEL / task / "t1.0_s0.per_question.json", items, qids)
        seeds = SEEDS[:2] if task == "arcyn" else SEEDS
        ix = question_draws(len(qids))
        pairs = defaultdict(list)
        for seed in seeds:
            policies = {"base": base}
            for arm in ("vote", "gold"):
                policies[arm] = sampled(
                    RL / f"{task}-{arm}-s{seed}/post/t1_s0.per_question.json", items, qids
                )
            for arm, (count, y) in policies.items():
                sat = count == 8
                details.append(
                    dict(
                        task=task,
                        seed=seed,
                        arm=arm,
                        questions=len(y),
                        wrong=(y == 0).sum(),
                        unanimous=sat.sum(),
                        wrong_unanimous=(sat & (y == 0)).sum(),
                        coverage=sat.mean(),
                        event=(sat & (y == 0)).mean(),
                        error_if_unanimous=1 - y[sat].mean() if sat.any() else "not found",
                        unanimous_if_error=sat[y == 0].mean(),
                    )
                )
            for left, right in (("vote", "gold"), ("vote", "base"), ("gold", "base")):
                (x, y), (z, w) = policies[left], policies[right]
                joint = (y == 0) & (w == 0)
                assert joint.any()
                sat_diff = (x == 8).astype(float) - (z == 8)
                event_diff = (x == 8) * (1.0 - y) - (z == 8) * (1.0 - w)
                auc_delta = auc_vector((x, y), ix) - auc_vector((z, w), ix)
                pairs[left, right].append((event_diff, auc_delta, joint.sum(), sat_diff[joint].mean()))
        for (left, right), values in pairs.items():
            events, aucs, ns, shared = map(np.array, zip(*values))
            for label, summary in (
                ("wrong_unanimous", estimate(events)),
                ("auc", intervals(aucs[:, 0], aucs[:, 1:].T)),
            ):
                results.append(
                    dict(
                        task=task,
                        left=left,
                        right=right,
                        metric=label,
                        questions=len(qids),
                        shared_wrong_n=" ".join(map(str, ns)),
                        share_difference_on_shared_errors=shared.mean(),
                        **summary,
                    )
                )
    table("unanimity.csv", results)
    table("unanimity_by_seed.csv", details)


def reread(folder, task, seed):
    import hashlib

    items, qids = questions(task)
    tag = f"t1.0_s{seed}"
    saved = index(load(folder / (tag + ".per_question.json")))
    groups = defaultdict(list)
    for r in lines(folder / (tag + ".jsonl")):
        groups[r["qid"]].append(r)
    assert list(saved) == list(items) and groups.keys() == items.keys()
    observations = {"strict": [], "loose": []}
    for q in qids:
        group = groups[q]
        assert sorted(r["sample"] for r in group) == list(range(8))
        for label in observations:
            keys = [
                read_key(r["text"], task) if label == "strict" else read_key_loose(r["text"], ALT[task])
                for r in group
            ]
            c = Counter(k for k in keys if k is not None)
            m = max(c.values(), default=0)
            winners = sorted(k for k in c if c[k] == m)
            digest = int(hashlib.sha256(q.encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng([seed, digest])
            key = winners[rng.integers(len(winners))] if winners else None
            if label == "strict":
                assert keys == saved[q]["keys"] and key == saved[q]["majority_key"]
            observations[label].append((m, int(key == items[q]["gold"]), int(len(winners) == 1)))
    return [items[q]["source_qid"] for q in qids], {k: np.array(v).T for k, v in observations.items()}


def scale():
    rows = []
    models = [SCHEDULE["models"][i].split("/")[-1] for i in (0, -1)]
    points = defaultdict(list)
    ids = None
    for seed in SEEDS:
        cells = {}
        for model in models:
            for task in ("arcyn", "arc4"):
                sources, pairs = reread(S1 / model / task, task, seed)
                if ids is None:
                    ids = sources
                assert ids == sources
                for label, v in pairs.items():
                    cells[model, task, label] = v
        keep = np.logical_and.reduce([v[2] for v in cells.values()])
        ix = question_draws(len(ids))
        for reader in ("strict", "loose"):
            for population in ("all", "common_unique"):
                change = []
                for model in models:
                    vals = []
                    for task in ("arcyn", "arc4"):
                        x, y, _ = cells[model, task, reader]
                        if population == "all":
                            vals.append(auc_vector((x, y), ix))
                        else:
                            # Same source draws across seeds despite different eligibility masks.
                            idx = np.vstack([np.arange(len(ids)), ix])
                            vals.append(paired_auc(x, y, idx, keep))
                    change.append(vals[0] - vals[1])
                points[reader, population].append(
                    (
                        change[1] - change[0],
                        change[0][0],
                        change[1][0],
                        len(ids) if population == "all" else keep.sum(),
                    )
                )
    for (reader, pop), values in points.items():
        v, a, b, counts = map(np.array, zip(*values))
        rows.append(
            dict(
                reader=reader,
                population=pop,
                questions_by_seed=" ".join(map(str, counts)),
                small_gap=a.mean(),
                large_gap=b.mean(),
                **intervals(v[:, 0], v[:, 1:].T),
            )
        )
    table("scale.csv", rows)


if __name__ == "__main__":
    {"greedy": greedy, "unanimity": unanimity, "scale": scale}[sys.argv[1]]()
