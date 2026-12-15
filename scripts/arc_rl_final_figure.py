"""Headline figure for E4 stage 2b: held-out accuracy after 32 GRPO updates, per answer format and reward. One marker
per training seed (x = seed collapsed: one answer took >= 90% of the 295 held-out answers), bar = seed mean, dashed
line = untrained model, dotted line = accuracy of always giving the most common gold answer.

Reads arc_rl_report.json written by scripts/arc_rl_report.py.

Usage: python scripts/arc_rl_final_figure.py --root runs/arc_formats_rl_v1_ginkgo [--out PATH]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"gold": "#257de0", "vote": "#f47230", "mix4": "#f2a600", "mix2": "#9b5de5"}
NAMES = {"vote": "majority vote\n(no labels)", "mix2": "gold on 1/8\nof questions", "mix4": "gold on 1/4\nof questions",
         "gold": "gold labels\n(all questions)"}
TITLES = {"arcyn": "yes / no", "arc2": "2 choices", "arc4": "4 choices"}
CONSTANT = {"arcyn": 50.2, "arc2": 50.2, "arc4": 27.1}  # best constant answer on the 295 eval questions (gold counts)
TEXT, GRID, MUTED = "#191919", "#e6e6e6", "#666666"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/arc_formats_rl_v1_ginkgo")
    ap.add_argument("--out", default="")
    ap.add_argument("--min-seeds", type=int, default=3, help="omit cells with fewer training seeds")
    args = ap.parse_args()
    root = Path(args.root)
    rep = json.loads((root / "arc_rl_report.json").read_text())
    # a format is shown only when both its vote and gold arms have >= min-seeds training seeds
    tasks = [t for t in ("arcyn", "arc2", "arc4")
             if all(len(rep["cells"].get(f"{t}/{r}", {"seeds": []})["seeds"]) >= args.min_seeds for r in ("vote", "gold"))]
    widths = [sum(1 for r in COLORS if len(rep["cells"].get(f"{t}/{r}", {"seeds": []})["seeds"]) >= args.min_seeds)
              for t in tasks]
    fig, axes = plt.subplots(1, len(tasks), figsize=(1.9 * sum(widths) + 1.4, 4.9), sharey=True, squeeze=False,
                             gridspec_kw={"width_ratios": widths})
    rng = np.random.default_rng(0)
    for ax, task in zip(axes[0], tasks):
        rewards = [r for r in ("vote", "mix2", "mix4", "gold")
                   if len(rep["cells"].get(f"{task}/{r}", {"seeds": []})["seeds"]) >= args.min_seeds]
        base = rep["base"][task]["accuracy"] * 100
        for i, r in enumerate(rewards):
            cell = rep["cells"][f"{task}/{r}"]
            acc = np.array(cell["accuracy"]) * 100
            collapsed = np.array(cell["top_share"]) >= 0.9
            ax.bar(i, acc.mean(), width=0.62, color=COLORS[r], alpha=0.28, edgecolor="none")
            ax.plot([i - 0.31, i + 0.31], [acc.mean()] * 2, color=COLORS[r], lw=2.2)
            xs = i + rng.uniform(-0.17, 0.17, len(acc))
            ax.scatter(xs[~collapsed], acc[~collapsed], s=46, color=COLORS[r], edgecolor="white", lw=1.2, zorder=3)
            ax.scatter(xs[collapsed], acc[collapsed], s=58, color=COLORS[r], marker="X", edgecolor="white", lw=0.8,
                       zorder=3)
            ax.text(i, 3, f"mean {acc.mean():.1f}%\n{collapsed.sum()}/{len(acc)} seeds\ncollapsed", ha="center",
                    va="bottom", fontsize=8.5, color=TEXT)
        ax.axhline(base, color="#555555", lw=1.2, ls="--")
        ax.axhline(CONSTANT[task], color="#9c9c9c", lw=1, ls=":")
        ax.set_xticks(range(len(rewards)))
        ax.set_xticklabels([NAMES[r] for r in rewards], fontsize=8.5, color=TEXT)
        ax.set_xlim(-0.55, len(rewards) - 0.45)
        ax.set_title(f"{TITLES[task]}  (untrained model {base:.1f}%)", color=TEXT, fontsize=11.5)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
    axes[0][0].set_ylabel("held-out accuracy after RL (%)", color=TEXT)
    fig.suptitle("GRPO on Qwen2.5-1.5B, 32 updates, 295 held-out ARC questions. Dot = one training seed; "
                 "X = collapsed (one answer >= 90% of answers).\nDashed: untrained model. Dotted: always giving the "
                 "most common correct answer.", color=TEXT, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out = Path(args.out) if args.out else root / "arc_rl_final.png"
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main()
