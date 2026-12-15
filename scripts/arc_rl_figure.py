"""Figure for E4 stage 2b: share of answers taken by the most common answer, and accuracy, on the 200 held-out dev
questions every 8 updates, per answer format and reward (thin lines: training seeds; thick: seed mean).

Reads arc_rl_report.json written by scripts/arc_rl_report.py.

Usage: python scripts/arc_rl_figure.py --root runs/arc_formats_rl_v1 [--out dist/arc_rl_collapse.png]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# reference palette slots 1-5 (validated: CVD and normal-vision separation pass; contrast WARN, so legend + markers)
COLORS = {"gold": "#257de0", "vote": "#f47230", "random": "#00b894", "mix4": "#f2a600", "mix2": "#9b5de5",
          "format": "#d63384"}
MARKERS = {"gold": "o", "vote": "s", "random": "^", "mix4": "D", "mix2": "v", "format": "P"}
LABELS = {"gold": "gold-label reward", "vote": "majority-vote reward", "random": "random reward",
          "mix4": "gold on 4 of 16 questions, vote on rest", "mix2": "gold on 2 of 16, vote on rest",
          "format": "format-only reward"}
TITLES = {"arc4": "4 choices", "arc2": "2 choices", "arcyn": "yes / no"}
TEXT, GRID = "#191919", "#e6e6e6"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/arc_formats_rl_v1")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    root = Path(args.root)
    rep = json.loads((root / "arc_rl_report.json").read_text())
    seeds_note: dict[str, dict[str, int]] = {}
    tasks = [t for t in ("arc4", "arc2", "arcyn") if any(k.startswith(t + "/") for k in rep["cells"])]
    fig, axes = plt.subplots(2, len(tasks), figsize=(3.8 * len(tasks), 6.8), sharex=True, squeeze=False)
    for j, task in enumerate(tasks):
        for i, metric in enumerate(("top_share", "accuracy")):
            ax = axes[i][j]
            for reward in ("gold", "mix4", "mix2", "vote", "random", "format"):
                cell = rep["cells"].get(f"{task}/{reward}")
                if not cell:
                    continue
                curves = []
                for seed, probes in cell["probes"].items():
                    steps = sorted(int(s) for s in probes)
                    ys = [probes[str(s)][metric] * 100 for s in steps]
                    ax.plot(steps, ys, color=COLORS[reward], lw=0.8, alpha=0.35)
                    curves.append(dict(zip(steps, ys)))
                common = sorted(set.intersection(*(set(c) for c in curves)))
                mean = [np.mean([c[s] for c in curves]) for s in common]
                ax.plot(common, mean, color=COLORS[reward], lw=2.2, marker=MARKERS[reward], ms=5,
                        label=LABELS[reward])
                seeds_note.setdefault(task, {})[reward] = len(curves)
            if metric == "top_share":
                ax.axhline(50 if task != "arc4" else 27, color="#9c9c9c", lw=1, ls="--")
                ax.set_ylim(0, 102)
                ax.set_title(TITLES[task], color=TEXT, fontsize=12)
                if j == 0:
                    ax.set_ylabel("most common answer (%)", color=TEXT)
            else:
                ax.set_ylim(0, 100)
                ax.set_xlabel("training update", color=TEXT)
                ax.text(0.02, 0.03, "seeds: " + ", ".join(f"{r} {n}" for r, n in seeds_note.get(task, {}).items()),
                        transform=ax.transAxes, va="bottom", fontsize=8, color="#666666")
                if j == 0:
                    ax.set_ylabel("held-out dev accuracy (%)", color=TEXT)
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors="#666666")
    handles, labels = axes[0][0].get_legend_handles_labels()
    for row in axes:
        for ax in row:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                if lab.split(" (")[0] not in [x.split(" (")[0] for x in labels]:
                    handles.append(h)
                    labels.append(lab)
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 3), frameon=False)
    fig.suptitle("Qwen2.5-1.5B, same ARC questions in each format. Thin lines: single training seeds; "
                 "thick: mean.\nDashed: share of the most common gold answer", 
                 color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    out = Path(args.out) if args.out else root / "arc_rl_collapse.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main()
