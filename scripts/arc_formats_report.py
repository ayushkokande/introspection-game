"""E4 stage 1 report: agreement by answer format on the same ARC questions (written before the run).

Reads ``<root>/<model>/<format>/t1.0_s<seed>.per_question.json`` from ``agreement_sweep.py`` with
``configs/arc_formats_sweep.json`` and prints, per model:

- per format, mean +- std across seeds: greedy / sample / majority accuracy, agreement, agreement above the
  uniform-guessing floor, readable share, AUROC, wrong-majority count;
- the primary contrast AUROC(arcyn) - AUROC(arc4) and the secondary AUROC(arc2) - AUROC(arc4): gap per seed, mean
  across seeds, and a paired bootstrap CI over source questions of the seed-averaged gap;
- yes/no checks: share of "yes" majorities, AUROC on gold-yes and gold-no items; arc2 accuracy by gold position.

Pass rule (card E4): format effect supported if the arcyn - arc4 gap is < 0 with CI excluding 0 at >= 2 of 3
sizes, with the gap negative in >= 4/5 seeds at those sizes.

Usage: PYTHONPATH=src:scripts python scripts/arc_formats_report.py [--root runs/arc_formats_v1]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from introspect.metrics import auroc

ROOT = Path(__file__).resolve().parents[1]
N_BOOT = 2000


def source(qid: str) -> str:
    return qid.split("-", 1)[1]


def uniform_floor(k: int, n: int = 8, draws: int = 200_000) -> float:
    """Expected share of the most common answer when n samples guess uniformly among k answers."""
    rng = np.random.default_rng(0)
    counts = np.apply_along_axis(lambda r: np.bincount(r, minlength=k).max(), 1, rng.integers(k, size=(draws, n)))
    return float(counts.mean() / n)


def load(root: Path, model: str, fmt: str, seeds: list[int], temp: float, items: dict) -> list[dict]:
    per_seed = []
    for s in seeds:
        name = f"t{temp:.1f}" if seeds == [0] else f"t{temp:.1f}_s{s}"
        path = root / model / fmt / f"{name}.per_question.json"
        if not path.exists():
            return []
        rows = {source(r["qid"]): r for r in json.loads(path.read_text())}
        per_seed.append(rows)
    return per_seed


def arrays(rows: dict, order: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return (np.array([rows[q]["agreement"] for q in order]),
            np.array([rows[q]["majority_correct"] for q in order], dtype=bool))


def safe_auroc(s: np.ndarray, y: np.ndarray) -> float:
    return auroc(s, y) if 0 < y.sum() < len(y) else np.nan


def gap_stats(a: list[dict], b: list[dict], order: list[str]) -> dict:
    """AUROC(b) - AUROC(a) per seed, its seed mean, and a question-bootstrap CI of the seed mean."""
    pairs = [(arrays(ra, order), arrays(rb, order)) for ra, rb in zip(a, b)]
    per_seed = [safe_auroc(*pb) - safe_auroc(*pa) for pa, pb in pairs]
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(N_BOOT):
        ix = rng.integers(len(order), size=len(order))
        boot.append(np.nanmean([safe_auroc(pb[0][ix], pb[1][ix]) - safe_auroc(pa[0][ix], pa[1][ix])
                                for pa, pb in pairs]))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"per_seed": per_seed, "mean": float(np.nanmean(per_seed)), "ci": [float(lo), float(hi)],
            "negative_seeds": int(sum(g < 0 for g in per_seed))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT / "runs/arc_formats_v1")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/arc_formats_sweep.json")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    seeds, temp = cfg["sampling_seeds"], cfg["temperatures"][0]
    data = ROOT / cfg["data"]
    items = {f: {source(json.loads(l)["qid"]): json.loads(l) for l in (data / f"{f}_eval.jsonl").open()}
             for f in cfg["tasks"]}
    floors = {"arc4": uniform_floor(4), "arc2": uniform_floor(2), "arcyn": uniform_floor(2)}
    out, lines, verdicts = {}, [], []
    lines.append(f"E4 stage 1: {len(seeds)} sampling seeds, T={temp}, strict reader. +- is std across seeds.")
    lines.append("CIs: paired bootstrap over source questions of the seed-averaged AUROC gap.")
    for model in [m.rsplit("/", 1)[-1] for m in cfg["models"]]:
        runs = {f: load(args.root, model, f, seeds, temp, items[f]) for f in cfg["tasks"]}
        if not all(runs.values()):
            lines.append(f"\n{model}: incomplete ({', '.join(f for f, r in runs.items() if not r)} missing)")
            continue
        order = sorted(set.intersection(*(set(r[0]) for r in runs.values())))
        lines.append(f"\n{model}  (n={len(order)} source questions)")
        lines.append("format  greedy%  sample%   major%   agree%  agree-floor  readable%  AUROC          wrong-maj")
        cell = {}
        for f, per_seed in runs.items():
            def stat(key):
                v = [np.mean([r[q][key] for q in order]) for r in per_seed]
                return np.mean(v), np.std(v)
            au = [safe_auroc(*arrays(r, order)) for r in per_seed]
            wrong = [sum(not r[q]["majority_correct"] for q in order) for r in per_seed]
            g, sa, mj, ag, rd = (stat(k) for k in ("greedy_correct", "sample_accuracy", "majority_correct",
                                                   "agreement", "readable"))
            cell[f] = {"greedy": g, "sample": sa, "majority": mj, "agreement": ag, "readable": rd,
                       "auroc_per_seed": au, "wrong_majorities": wrong}
            lines.append(f"{f:6} {100*g[0]:7.1f}  {100*sa[0]:5.1f}+-{100*sa[1]:.1f}  {100*mj[0]:5.1f}+-{100*mj[1]:.1f}"
                         f"  {100*ag[0]:5.1f}  {100*(ag[0]-floors[f]):+9.1f}    {100*rd[0]:7.1f}  "
                         f"{np.nanmean(au):.3f}+-{np.nanstd(au):.3f}  {np.mean(wrong):5.1f}")
        primary = gap_stats(runs["arc4"], runs["arcyn"], order)
        secondary = gap_stats(runs["arc4"], runs["arc2"], order)
        for name, g in (("arcyn - arc4", primary), ("arc2 - arc4", secondary)):
            lines.append(f"AUROC {name}: {g['mean']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]  per seed "
                         + " ".join(f"{x:+.3f}" for x in g["per_seed"]) + f"  ({g['negative_seeds']}/{len(seeds)} < 0)")
        supported = primary["ci"][1] < 0 and primary["negative_seeds"] >= 4
        verdicts.append(supported)
        yn = runs["arcyn"]
        yes_share = np.mean([np.mean([r[q]["majority_key"] == "yes" for q in order]) for r in yn])
        by_gold = {}
        for gold in ("yes", "no"):
            sub = [q for q in order if items["arcyn"][q]["gold"] == gold]
            by_gold[gold] = float(np.nanmean([safe_auroc(*arrays(r, sub)) for r in yn]))
        pos = {}
        for letter in ("A", "B"):
            sub = [q for q in order if items["arc2"][q]["gold"] == letter]
            pos[letter] = float(np.mean([np.mean([r[q]["majority_correct"] for q in sub]) for r in runs["arc2"]]))
        lines.append(f"arcyn: 'yes' majorities {100*yes_share:.1f}%; AUROC on gold-yes {by_gold['yes']:.3f}, "
                     f"gold-no {by_gold['no']:.3f}.  arc2 majority accuracy, gold A {100*pos['A']:.1f}% / "
                     f"gold B {100*pos['B']:.1f}%")
        out[model] = {"cells": cell, "primary_arcyn_minus_arc4": primary, "secondary_arc2_minus_arc4": secondary,
                      "primary_supported_at_this_size": supported, "arcyn_yes_majority_share": yes_share,
                      "arcyn_auroc_by_gold": by_gold, "arc2_majority_accuracy_by_gold_position": pos}
    if len(verdicts) == len(cfg["models"]):
        n = sum(verdicts)
        lines.append(f"\nPass rule: format effect supported at {n}/3 sizes -> "
                     + ("SUPPORTED" if n >= 2 else "NOT SUPPORTED"))
    print("\n".join(lines))
    (args.root / "e4_report.txt").write_text("\n".join(lines) + "\n")
    (args.root / "e4_report.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
