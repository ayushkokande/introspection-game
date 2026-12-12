"""Condense audit results without pooling seeds, formats or duplicated records."""

import csv
from collections import Counter, defaultdict

from evidence import MODEL, OUT, RL, TASKS, D, R, dump, lines, np, stats, table
from scipy.stats import binomtest


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def summary():
    result = {}
    for task in TASKS:
        train, ev = [lines(D / f"{task}_{s}.jsonl") for s in ("train", "eval")]

        def stems(rows):
            return {" ".join(x["question"].split("\n\n")[0].lower().split()): x["qid"] for x in rows}

        overlapping = set(stems(train)) & set(stems(ev))
        ids = [stems(train)[k] for k in sorted(overlapping)]
        hits = []
        for d in sorted(RL.glob(task + "-*-s*")):
            if d.is_dir():
                qids = {q for r in lines(d / "samples.jsonl") for q in r["all_qids"]}
                if qids.intersection(ids):
                    hits.append(d.name)
        result[task] = dict(
            train_ids=ids,
            eval_ids=[stems(ev)[k] for k in sorted(overlapping)],
            train_exposure=hits,
            dev_exposure=sorted(
                set(ids) & {r["qid"] for r in lines(RL / f"{task}-gold-s0/probe/eval_step000.jsonl")}
            ),
        )
    rows = read("health.csv")
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"], r["arm"]].append(r)
    checks = []
    for (task, arm), g in sorted(groups.items()):

        def vs(k):
            return np.array([float(r[k]) for r in g])

        n = len(g)
        hits = int(sum(vs("share") >= 0.9))
        ci = binomtest(hits, n).proportion_ci()
        est = stats(vs("accuracy")) if arm != "zero" else stats([vs("accuracy")[0]])
        checks.append(
            dict(
                task=task,
                arm=arm,
                **est,
                top90=hits,
                exact_lo=ci.low if arm != "zero" else "",
                exact_hi=ci.high if arm != "zero" else "",
                reward_up_dev_down=sum(r["reward_up_dev_down"] == "True" for r in g),
                reward_up_train_down=sum(
                    (vs("reward_late") > vs("reward_early"))
                    & (vs("train_acc_late") < vs("train_acc_early"))
                ),
                zero_signal_steps=sum(vs("zero_signal")),
                max_kl=max(vs("max_kl")),
                max_grad=max(vs("max_grad")),
                clipped_steps=sum(vs("clipped")),
                max_cut=max(vs("max_cut")),
                max_tokens=max(vs("max_train_length")),
                top_mean=vs("share").mean(),
                top_min=min(vs("share")),
                top_max=max(vs("share")),
                illegal=sum(vs("illegal")),
                multibox=sum(vs("multibox")),
                **{
                    k: vs(k).mean()
                    for k in (
                        "readable",
                        "reward_early",
                        "reward_late",
                        "train_acc_early",
                        "train_acc_late",
                        "mean_tokens_early",
                        "mean_tokens_late",
                        "mean_tokens",
                        "dev_start",
                        "dev_end",
                        "signal_groups_early",
                        "signal_groups_late",
                    )
                },
            )
        )
    table("arms.csv", checks)
    samples = read("sampling.csv")
    groups = defaultdict(list)
    for r in samples:
        if r["source"] == "E4" and MODEL in r["raw"]:
            groups[(r["task"], "base")].append(r)
        elif r["source"] == "post" and "/base-" not in r["raw"]:
            groups[(r["task"], r["raw"].split("/")[-3].split("-")[1])].append(r)
    cells = []
    for (task, arm), g in sorted(groups.items()):

        def vs(k):
            return np.array([float(r[k]) for r in g])

        cells.append(
            dict(
                task=task,
                arm=arm,
                **stats(vs("auc")),
                censored=sum(vs("saturated") > 0.8),
                invalid_letters=sum(vs("invalid_letter")),
                **{
                    k: vs(k).mean()
                    for k in (
                        "agreement",
                        "saturated",
                        "unanimous_wrong",
                        "majority",
                        "brier_share",
                        "readable",
                    )
                },
            )
        )
    table("confidence.csv", cells)
    for key in ("arc4", "arc2", "arcyn"):
        v = next(r for r in checks if r["task"] == key and r["arm"] == "vote")
        gold = next(r for r in checks if r["task"] == key and r["arm"] == "gold")
        result[key]["gold_minus_vote_top90"] = gold["top90"] - v["top90"]
    result["ckpt_pairs"] = len(read("checkpoints.csv"))

    def collapsed(task):
        return {
            r["seed"]: float(r["share"]) >= 0.9 for r in rows if r["task"] == task and r["arm"] == "vote"
        }

    a, b = collapsed("arc4"), collapsed("arcyn")
    assert a.keys() == b.keys()
    discordant = [s for s in a if a[s] != b[s]]
    result["discordant_seeds"] = discordant
    result["arc4_exact_paired_collapse_vs_yn"] = (
        binomtest(sum(a[s] for s in discordant), len(discordant)).pvalue if discordant else 1
    )
    dev = next((R / "step0_dev").glob("*/gsm8k_dev.greedy.jsonl"))
    greedy = lines(dev)
    sampled = lines(dev.with_name("gsm8k_dev.seed0.jsonl"))
    result["local_step0"] = {
        "greedy_ids": len({r["qid"] for r in greedy}),
        "sampled_ids": len({r["qid"] for r in sampled}),
        "complete_groups": sum(n == 8 for n in Counter(r["qid"] for r in sampled).values()),
    }
    result["zero_cost_gpu_hours"] = 0
    dump("exposure.json", result)


if __name__ == "__main__":
    summary()
