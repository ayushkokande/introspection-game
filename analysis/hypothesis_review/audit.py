"""Verify data, rollouts, probe/final predictions and the historical accuracy contrasts."""

import hashlib
import re
import tarfile
from collections import defaultdict
from functools import lru_cache
from itertools import combinations

from evidence import (
    E3,
    MODEL,
    RD,
    RL,
    S1,
    TASKS,
    Counter,
    D,
    Path,
    dump,
    effect,
    index,
    lines,
    load,
    np,
    sha,
    table,
    top,
    training_dirs,
)
from prepare_arc_formats import build

from introspect.tasks import gold_keys, read_key

meta = Counter()
data_checks = []
health = []
accuracy = defaultdict(dict)
policy = defaultdict(list)
first = defaultdict(list)
curves = []
summary = {}


def text(row):
    return " ".join(row["question"].lower().split())


def overlaps(folder, train, ev, replay=False):
    a, b = lines(folder / f"{train}.jsonl"), lines(folder / f"{ev}.jsonl")
    row = dict(root=str(folder), train=train, evaluation=ev, train_n=len(a), eval_n=len(b))
    for label, fn in [
        ("id", lambda r: r["qid"]),
        ("text", text),
        ("stem", lambda r: text({"question": r["question"].split("\n\n")[0]})),
    ]:
        x, y = {fn(r) for r in a}, {fn(r) for r in b}
        row.update(
            {
                label + "_train_dups": len(a) - len(x),
                label + "_eval_dups": len(b) - len(y),
                label + "_intersection": len(x & y),
            }
        )
        # Defaults in runs/s1code.tgz, scripts/grpo.py. Reconstruction, not observed logs.
        used = {fn(a[i]) for i in np.random.default_rng(0).permutation(len(a))[: 32 * 16]}
        row[label + "_S1_replay_overlap"] = len(used & y) if replay else ""
    data_checks.append(row)


def datasets():
    for folder in (Path("data"), RD, D):
        for p in sorted(folder.glob("*_eval.jsonl")):
            overlaps(folder, p.stem.replace("_eval", "_train"), p.stem, folder == Path("data"))
    for ev in ("gsm8k_test", "gsm8k_dev", "gsm8k_calib", "math500", "math_dev"):
        overlaps(Path("data"), "gsm8k_train" if ev.startswith("gsm") else "math_train", ev)
    for a, b in combinations(("gsm8k_calib", "gsm8k_dev", "gsm8k_test"), 2):
        overlaps(Path("data"), a, b)
    overlaps(Path("data"), "math_dev", "math500")
    table("splits.csv", data_checks)
    for split, seed in (("train", 0), ("eval", 1)):
        regenerated = build(lines(RD / f"arc_{split}.jsonl"), seed)
        for task in TASKS:
            rows = lines(D / f"{task}_{split}.jsonl")
            assert regenerated[task] == rows
            assert len({r["source_qid"] for r in rows}) == len(rows)
            summary[f"{task}_{split}"] = Counter(r["gold"] for r in rows)
    for folder in (S1, RL):
        bad = []
        for line in (folder / "SHA256SUMS").read_text().splitlines():
            checksum, rel = line.split(maxsplit=1)
            p = folder / rel.split("/", 1)[1]
            if not p.exists() or sha(p) != checksum:
                bad.append(str(p))
            meta[folder.name + "_manifest_entries"] += 1
        summary[folder.name + "_manifest_failures"] = bad
    for name in ("MANIFEST", "MANIFEST_tasks"):
        for line in (Path("data") / name).read_text().splitlines():
            digest, fname = line.split()
            assert sha(Path("data") / fname) == digest
    summary["S1_manifest_equal"] = sha("runs/MANIFEST_tasks.local") == sha("data/MANIFEST_tasks")
    summary["E3_eval_reused_in_E4"] = len(
        set(load(E3 / "plan.json")["qids"]["arc"]) & {r["source_qid"] for r in lines(D / "arc4_eval.jsonl")}
    )


@lru_cache(None)
def data(folder, task, split):
    return index(lines(folder / f"{task}_{split}.jsonl"))


def evaluate(path, items, task):
    a = index(lines(path))
    assert list(a) == list(items), path
    keys = [read_key(r["text"], task) for r in a.values()]
    assert keys == [r["key"] for r in a.values()]
    y = np.array([k in gold_keys(it) for k, it in zip(keys, items.values())], float)
    assert np.array_equal(y, [r["correct"] for r in a.values()])
    s = load(path.with_suffix(".json"))
    assert len(a) == s["n"]
    rates = dict(
        accuracy=y.mean(),
        readable=1 - keys.count(None) / len(keys),
        truncated=np.mean([r["truncated"] for r in a.values()]),
        mean_tokens=np.mean([r["n_tokens"] for r in a.values()]),
    )
    assert all(np.isclose(v, s[k]) for k, v in rates.items())
    mode, share = top(keys)
    meta["scored_greedy_rows"] += len(y)
    return (
        y,
        keys,
        dict(
            **rates,
            top=mode,
            share=share,
            illegal=sum(k is not None and k not in {"A", "B"} for k in keys) if task == "arc2" else 0,
            multibox=sum(len(re.findall(r"\\(?:boxed|fbox)\s*\{", r["text"])) > 1 for r in a.values()),
        ),
    )


def rewards(s, items, a, k):
    g = a["group"]
    keys = np.array(s["all_keys"], object).reshape(a["batch_q"], g)
    truth = np.array([[x in gold_keys(items[q]) for x in group] for q, group in zip(s["all_qids"], keys)])
    assert np.array_equal(truth.ravel(), s["all_correct"])
    agree = np.zeros_like(truth)
    for i, group in enumerate(keys):
        winner = top(list(group))[0]
        if winner is not None:
            agree[i] = group == winner
    kind = a["reward"]
    obs = np.array(s["all_rewards"]).reshape(keys.shape)
    if kind == "mix":
        expected = agree.copy()
        expected[:k] = truth[:k]
    elif kind == "random":
        expected = np.random.default_rng([a["seed"], s["step"] - 1]).random(keys.shape) < 0.5
    elif kind == "certainty":
        expected = obs  # raw logits unavailable
        meta["certainty_steps_aggregate_only"] += 1
    else:
        expected = dict(zero=np.zeros_like(obs), gold=truth, vote=agree, format=np.not_equal(keys, None))[
            kind
        ]
    assert np.array_equal(expected, obs) and np.isfinite(obs).all()
    v = agree.astype(float) - agree.mean(1, keepdims=True)
    c = truth.astype(float) - truth.mean(1, keepdims=True)
    return dict(
        reward=obs.mean(),
        agree=agree.mean(),
        train_acc=truth.mean(),
        readable=(np.not_equal(keys, None)).mean(),
        signal_groups=(obs.std(1) > 0).mean(),
        vote_gold_opposed_groups=((v * c).mean(1) < -1e-8).mean(),
        vote_gold_aligned_groups=((v * c).mean(1) > 1e-8).mean(),
    )


@lru_cache(None)
def bundled_sha(name):
    with tarfile.open("dist/all-tasks-burst.tgz") as bundle:
        f = bundle.extractfile("agreement-sweep-v1/" + name)
        return hashlib.sha256(f.read()).hexdigest()


def run(d):
    a, p = load(d / "args.json"), load(d / "provenance.json")
    ident = load(d / "run_identity.json")
    assert ident.pop("provenance") == p and all(a[x] == v for x, v in ident.items())
    task, seed, folder = a["task"], a["seed"], Path(a["data"])
    assert all(sha(folder / x) == v for x, v in p["data"].items())
    diff = [x for x, v in p["code"].items() if sha(x) != v]
    e4 = folder == D
    if e4:
        assert not diff
        assert p["packages"] == load(RL / "arc4-gold-s0/provenance.json")["packages"]
    else:
        assert all(bundled_sha(x) == p["code"][x] for x in diff)
        summary["S2_source_deltas_verified_in_bundle"] = diff
    train, ev = data(folder, task, "train"), data(folder, task, "eval")
    order = np.random.default_rng(20261202).permutation(len(train))
    ids = list(train)
    dev = {ids[i]: train[ids[i]] for i in sorted(order[: a["dev_n"]])}
    pool = [ids[i] for i in sorted(order[a["dev_n"] :])]
    assert not set(dev) & set(pool) and not set(train) & set(ev)
    assert not {text(i) for i in train.values()} & {text(i) for i in ev.values()}
    draws = [pool[i] for i in np.random.default_rng(seed).permutation(len(pool))]
    logs, samples = lines(d / "train_log.jsonl"), lines(d / "samples.jsonl")
    if not logs:
        assert "moved" in d.name and not samples
        return
    policy["E4" if e4 else "S2_" + task + "_" + d.parent.name].append(
        {x: v for x, v in a.items() if x not in ("task", "reward", "out", "seed")}
    )
    k = 0
    if a["reward"] == "mix":
        info = load(d.with_suffix(".mix.json"))
        k = info["gold_per_batch"]
        assert sha("scripts/grpo_mix.py") == info["grpo_mix_sha256"]
    arm = a["reward"] + (str(k) if k else "")
    if e4:
        assert d.name == f"{task}-{arm}-s{seed}"
    assert len(logs) == len(samples) == a["steps"]
    observed = []
    for i, (record, s) in enumerate(zip(logs, samples), 1):
        assert i == record["step"] == s["step"]
        assert all(np.isfinite(v) for v in record.values() if v is not None)
        assert all(np.isclose(record[x], v) for x, v in rewards(s, train, a, k).items()), (d, i)
        observed.extend(s["all_qids"])
    assert not e4 or len(set(observed)) == len(observed) == 512
    assert observed == [draws[i % len(draws)] for i in range(len(observed))]
    meta["train_steps"] += len(logs)
    meta["train_rollouts"] += len(observed) * a["group"]
    # Within a format and seed, also check the realized first batch before any update.
    first[(str(folder), task, seed, a["dev_n"])].append(samples[0]["all_keys"])
    probes = []
    for pr in lines(d / "probe_log.jsonl"):
        step = pr["step"]
        y, keys, vals = evaluate(d / f"probe/eval_step{step:03d}.jsonl", dev, task)
        assert np.isclose(pr["accuracy"], y.mean())
        probes.append((step, y, keys, vals))
        curves.append(dict(path=str(d), step=step, **vals))
    assert [r[0] for r in probes] == list(range(0, a["steps"] + 1, a["probe_every"])), d
    if arm == "zero":
        assert probes[0][2] == probes[-1][2]
        assert sha(d / "probe/eval_step000.jsonl") == sha(d / "probe/eval_step004.jsonl")
    if e4:
        y, keys, vals = evaluate(d / "eval_final.jsonl", ev, task)
        rep = report["cells"][task + "/" + arm]
        j = rep["seeds"].index(seed)
        for col, value in (
            ("accuracy", y.mean()),
            ("top_share", vals["share"]),
            ("mean_tokens", vals["mean_tokens"]),
        ):
            assert np.isclose(rep[col][j], value)
        accuracy[task][arm, seed] = y
        post = d / "post/greedy.jsonl"
        if post.exists():
            alt = index(lines(post))
            assert set(alt) == set(ev)
            meta["post_greedy_key_disagreements"] += sum(
                read_key(alt[q]["text"], task) != key for q, key in zip(ev, keys)
            )
            meta["post_greedy_pairs"] += len(ev)
    else:
        vals = probes[-1][3]
        if arm != "zero":
            accuracy[task][arm, seed] = probes[-1][1]
            accuracy[task]["base_" + arm, seed] = probes[0][1]
    w = a["probe_every"]

    def avg(field, chunk):
        return np.mean([record[field] for record in chunk])

    early, late = logs[:w], logs[-w:]
    row = dict(
        path=str(d),
        task=task,
        arm=arm,
        seed=seed,
        steps=len(logs),
        prompts=len(observed),
        unique=len(set(observed)),
        max_kl=max(record["kl"] for record in logs),
        max_grad=max(record["grad_norm"] for record in logs),
        clipped=sum(record["grad_norm"] > 1 for record in logs),
        zero_signal=sum(record["signal_groups"] == 0 for record in logs),
        max_train_length=max(record["mean_tokens"] for record in logs),
        max_cut=max(record["truncated"] for record in logs),
        dev_start=probes[0][3]["accuracy"],
        dev_end=probes[-1][3]["accuracy"],
        **vals,
    )
    for f in ("reward", "train_acc", "readable", "mean_tokens", "truncated", "kl", "signal_groups"):
        row[f + "_early"], row[f + "_late"] = avg(f, early), avg(f, late)
    row["reward_up_dev_down"] = (
        row["reward_late"] > row["reward_early"] and row["dev_end"] < row["dev_start"]
    )
    health.append(row)


def contrasts():
    rows = []
    for task, arr in accuracy.items():
        e4 = task in TASKS
        arms = sorted({a for a, s in arr if not a.startswith("base")})
        if e4:
            base = evaluate(RL / f"base-{task}/eval_base.jsonl", data(D, task, "eval"), task)
            alt = index(lines(S1 / MODEL / task / "greedy.jsonl"))
            summary[task + "_base"] = dict(
                base[2],
                sweep_key_diff=sum(
                    read_key(alt[q]["text"], task) != k for q, k in zip(data(D, task, "eval"), base[1])
                ),
            )
        else:
            summary[task + "_pilot_distinct_baselines"] = len({arr["base_" + a, 0].tobytes() for a in arms})
        for left, right in [(a, "base") for a in arms] + list(combinations(arms, 2)):
            seeds = sorted(s for a, s in arr if a == left and (right == "base" or (right, s) in arr))
            diff = []
            for s in seeds:
                ref = arr[right, s] if right != "base" else (base[0] if e4 else arr["base_" + left, s])
                diff.append(arr[left, s] - ref)
            out = effect(diff)
            if e4:
                # Historical percentile draws use sorted ids. Match the original row order for reproduction.
                idx = np.argsort(list(data(D, task, "eval")))
                out = effect(np.asarray(diff)[:, idx])
                if right == "base" or (left, right) == ("gold", "vote"):
                    cmp = (
                        report["cells"][task + "/" + left]
                        if right == "base"
                        else report["gold_minus_vote"][task]
                    )
                    prefix = "delta_" if right == "base" else ""
                    assert np.isclose(out["mean"], cmp[prefix + "mean"])
                    assert np.allclose([out["q_low"], out["q_high"]], cmp[prefix + "ci"])
                    assert np.allclose([out["t_low"], out["t_high"]], cmp[prefix + "seed_t_ci"])
                    meta["reproduced_contrasts"] += 1
            rows.append(dict(task=task, split="eval" if e4 else "dev", left=left, right=right, **out))
    table("contrasts.csv", rows)


if __name__ == "__main__":
    report = load(RL / "arc_rl_report.json")
    datasets()
    for d in training_dirs():
        run(d)
    assert all(all(r == v[0] for r in v) for v in policy.values())
    assert all(all(row == v[0] for row in v) for v in first.values())
    summary["settings"] = {k: v[0] for k, v in policy.items()}
    summary["first_batch_key_variants"] = {str(k): len({tuple(x) for x in v}) for k, v in first.items()}
    table("health.csv", health)
    table("probes.csv", curves)
    contrasts()
    summary["counts"] = dict(meta)
    dump("validation.json", summary)
