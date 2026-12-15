"""Regenerate the three figures and check the paper's worked example. CPU only."""
from pathlib import Path
import csv
import json
import os
from statistics import mean

HERE = Path(__file__).resolve().parent
REVIEW, ROOT = HERE.parent / "results", HERE.parents[2]
RUNS = ROOT / "runs"
TRAIN = RUNS / "arc_formats_rl_v1_ginkgo"
SWEEP = RUNS / "arc_formats_v1_ginkgo" / "Qwen2.5-1.5B-Instruct"
DATA = ROOT / "data/arc_formats_v1"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "build/mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

mpl.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "text.color": "#182738", "axes.labelcolor": "#182738",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "xtick.color": "#33465a", "ytick.color": "#33465a",
                     "xtick.major.size": 0, "ytick.major.size": 0,
                     "legend.frameon": False, "pdf.fonttype": 42})
VOTE, GOLD, BASE, GRAY = "#b54119", "#006b80", "#495766", "#dce2e8"
seeds = list(range(5))
tasks = {"arcyn": "Verification", "arc2": "Two choices", "arc4": "Four choices"}


def csvrows(name):
    with (REVIEW / name).open() as f:
        return list(csv.DictReader(f))


def readlines(path):
    with path.open() as f:
        return [json.loads(row) for row in f]


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def seed_figure():
    health = csvrows("health.csv")
    fig, axes = plt.subplots(1, 3, figsize=(5.48, 1.91))
    fig.subplots_adjust(left=.103, right=.976, bottom=.215, top=.708, wspace=.25)
    report = {}
    for i, (ax, (task, title)) in enumerate(zip(axes, tasks.items())):
        arms = {a: sorted((d for d in health if d["task"] == task and d["arm"] == a),
                          key=lambda d: int(d["seed"])) for a in ("vote", "gold")}
        values = {a: np.array([float(d["accuracy"]) for d in rows]) * 100
                  for a, rows in arms.items()}
        contrast, = [d for d in csvrows("contrasts.csv") if d["task"] == task
                     and d["split"] == "eval" and d["left"] == "vote" and d["right"] == "base"]
        base = values["vote"].mean() - 100 * float(contrast["mean"])
        assert all([int(d["seed"]) for d in rows] == seeds for rows in arms.values())
        ref = json.loads((REVIEW / "validation.json").read_text())[task + "_base"]
        assert abs(base - 100 * ref["accuracy"]) < 1e-10
        ax.set_title(title, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRAY, lw=.5)
        ax.axvline(base, ls=(0, (2, 2)), color=BASE, lw=1.1)
        ax.hlines(seeds, values["vote"], values["gold"], color="#899cac", lw=1.4)
        for arm, color, marker in [("vote", VOTE, "o"), ("gold", GOLD, "D")]:
            ax.plot(values[arm], seeds, color=color, ls="", marker=marker, ms=5,
                    mec="white", mew=.5)
        ax.set(xticks=[25, 50, 75], xlim=(19, 93), ylim=(4.5, -.5),
               yticks=seeds, yticklabels=seeds if i == 0 else [""] * 5)
        if i == 0:
            ax.set_ylabel("Seed")
        report[task] = dict(base=base, **{k: v.tolist() for k, v in values.items()})
    fig.legend(handles=[Line2D([], [], color=VOTE, marker="o", ls="", label="Vote"),
                        Line2D([], [], color=GOLD, marker="D", ls="", label="Gold"),
                        Line2D([], [], color=BASE, ls="--", label="Base")],
               ncol=3, loc="upper center", bbox_to_anchor=(.51, 1.035), handletextpad=.4)
    fig.text(.53, .012, "Greedy accuracy (%)", ha="center")
    save(fig, "paired")
    return report


def trajectories():
    probes = csvrows("probes.csv")
    fig, axes = plt.subplots(1, 3, figsize=(5.48, 2.10))
    fig.subplots_adjust(left=.065, right=.968, bottom=.201, top=.72, wspace=.32)
    info = {}
    for arm, color, mark in [("gold", GOLD, "D"), ("vote", VOTE, "o")]:
        acc, top, agree, signal = [], [], [], []
        for s in seeds:
            d = TRAIN / f"arcyn-{arm}-s{s}"
            train = readlines(d / "train_log.jsonl")
            assert [t["step"] for t in train] == list(range(1, 33))
            if arm == "vote":
                assert all(t["reward"] == t["agree"] for t in train)
            rows = [r for r in probes if r["path"] == str(d.relative_to(ROOT))]
            assert [int(r["step"]) for r in rows] == list(range(0, 33, 8))
            acc.append([float(r["accuracy"]) for r in rows])
            top.append([float(r["share"]) for r in rows])
            for dest, key in [(agree, "agree"), (signal, "signal_groups")]:
                dest.append([mean(t[key] for t in train[k:k+8]) for k in range(0, 32, 8)])
        info[arm] = {"signal": np.mean(signal, axis=0).tolist()}
        for i, (ax, rows, title) in enumerate(zip(axes, [agree, top, acc],
                ["Train agreement", "Dev top answer", "Dev accuracy"])):
            x = list(range(8 if i == 0 else 0, 33, 8))
            vals = np.array(rows) * 100
            info[arm][title] = vals.mean(0).tolist()
            ax.set_title(title, pad=6)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRAY, lw=.55)
            ax.set(xlim=(x[0]-1, 33), xticks=x, ylim=(36, 103), yticks=[40, 60, 80, 100])
            ax.plot(x, vals.T, lw=.7, color=color, alpha=.24)
            ax.plot(x, vals.mean(0), lw=1.7, color=color, marker=mark, ms=4, label=arm.title())
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper center",
               bbox_to_anchor=(.5, 1.035))
    fig.text(.51, .012, "Training update", ha="center")
    save(fig, "training")
    return info


def example():
    # Selection uses only the untrained draw. No post-training result determines eligibility.
    qid = "arc2-test-NAEP_2000_4_S12+3"
    excluded = json.loads((REVIEW / "exposure.json").read_text())["arc2"]["eval_ids"]
    items = {d["qid"]: d for d in readlines(DATA / "arc2_eval.jsonl") if d["qid"] not in excluded}
    assert len(items) == 294 and items[qid]["gold"] == "A"
    question = {task: next(d for d in readlines(DATA / f"{task}_eval.jsonl")
                           if d["source_qid"] == items[qid]["source_qid"]) for task in tasks}

    def loadkeys(path):
        rows = json.loads(path.read_text())
        keys = {d["qid"]: d["keys"] for d in rows if d["qid"] in items}
        assert keys.keys() == items.keys() and len(rows) == 295
        assert all(len(k) == 8 for k in keys.values())
        return keys

    base = loadkeys(SWEEP / "arc2/t1.0_s0.per_question.json")
    subset = [k for k in items if base[k] == [items[k]["gold"]] * 8]
    assert len(subset) == 25 and qid in subset
    # Wind first, then group by correct answer in original dataset order.
    subset.sort(key=lambda k: (k != qid, items[k]["gold"]))
    n_a = sum(items[k]["gold"] == "A" for k in subset)
    report = {"question": question, "order": subset, "correct_A": n_a, "base_example": base[qid]}
    fig, axes = plt.subplots(1, 2, figsize=(5.48, 1.77))
    fig.subplots_adjust(left=.093, bottom=.23, right=.968, top=.682, wspace=.17)
    for ax, arm in zip(axes, ["gold", "vote"]):
        grid, wind = [], []
        for s in seeds:
            keys = loadkeys(TRAIN / f"arc2-{arm}-s{s}/post/t1_s0.per_question.json")
            wind.append(keys[qid])
            row = []
            for k in subset:
                a = keys[k][0]
                if a is not None and keys[k] == [a] * 8:
                    row.append(1 if a == items[k]["gold"] else -1)
                else:
                    row.append(0)
            grid.append(row)
        assert wind[0] == (["A"] if arm == "gold" else ["B"]) * 8
        counts = [row.count(-1) for row in grid]
        report[arm] = {"wind": wind, "codes": grid, "wrong_by_seed": counts}
        palette = mpl.colors.ListedColormap([VOTE, GRAY, GOLD])
        ax.pcolormesh(np.arange(26), np.arange(6), np.array(grid), cmap=palette, vmin=-1, vmax=1,
                      linewidth=.52, edgecolors="white")
        ax.set_title(arm.title(), pad=4)
        ax.set(ylim=(5, 0), yticks=np.arange(5) + .5, yticklabels=seeds,
               xticks=[n_a/2, (n_a+25)/2], xticklabels=["Key A", "Key B"])
        ax.axvline(n_a, color="white", lw=2.8)
        ax.axvline(n_a, color=BASE, lw=.75)
        if arm == "gold":
            ax.set_ylabel("Seed")
    fig.legend(handles=[Patch(color=GOLD, label="All correct"), Patch(color=VOTE, label="All wrong, same key"),
                        Patch(color=GRAY, label="No unanimity")], ncol=3, loc="upper center",
               bbox_to_anchor=(.5, 1.015), handlelength=1.1, handletextpad=.45, columnspacing=1.45)
    save(fig, "reversals")
    return report


if __name__ == "__main__":
    result = {"greedy_full_percent": seed_figure(), "verification": trajectories(),
              "initially_correct": example()}
    (HERE / "figure_data.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Checked all source groups and regenerated figures.")
    print("Initial A count", result["initially_correct"]["correct_A"])
    for arm in ("gold", "vote"):
        print(arm, result["initially_correct"][arm]["wrong_by_seed"], result["verification"][arm])
