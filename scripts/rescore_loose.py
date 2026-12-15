"""Rescore saved agreement-sweep answers with the loose reader; strict and loose results side by side.

No generation: reads the raw texts saved by ``agreement_sweep.py run`` under ``--src`` and writes a NEW root
(``--out``), so the original strict results are never touched. Scoring is the sweep's own ``summarize`` with only
the answer reader swapped. The reader's sha256 is recorded in ``<out>/provenance.json``.

    PYTHONPATH=src:scripts python scripts/rescore_loose.py --src runs/agreement_sweep_v1 --out runs/agreement_sweep_v1_loose
    PYTHONPATH=src:scripts python scripts/rescore_loose.py --dev runs/reader_dev_v1     # recovery audit on train questions
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def strict_and_loose(items, sampled, greedy):
    import local_baseline
    from introspect.tasks import read_key
    from loose_reader import read_key_loose

    out = {}
    for name, reader in (("strict", read_key), ("loose", read_key_loose)):
        local_baseline.read_key = reader  # score_group / summarize look the reader up at call time
        out[name] = local_baseline.summarize(items, sampled, greedy, 0)
    local_baseline.read_key = read_key
    return out


def rescore(src: Path, out: Path) -> None:
    from agreement_sweep import slug, temperature_name
    from local_baseline import groups, write_json
    from introspect.integrity import read_jsonl

    plan = json.loads((src / "plan.json").read_text())
    cfg = plan["config"]
    out.mkdir(parents=True, exist_ok=True)
    reader = ROOT / "scripts/loose_reader.py"
    write_json(out / "provenance.json", {"source_root": str(src), "source_plan_sha256":
                                         hashlib.sha256((src / "plan.json").read_bytes()).hexdigest(),
                                         "loose_reader_sha256": hashlib.sha256(reader.read_bytes()).hexdigest()})
    lines = ["Agreement sweep rescored: strict (boxed only) vs loose (box, else a stated final answer).",
             "Exploratory: 100 questions/cell, one sampling seed; CIs bootstrap questions only.",
             f"{'model':22} {'task':6} {'T':>3} | {'readable%':>15} | {'sample acc%':>15} | {'vote%':>13} | "
             f"{'agreement%':>13} | AUROC strict [CI]  -> loose [CI]"]
    cells = []
    for model in cfg["models"]:
        for task in cfg["tasks"]:
            folder = src / slug(model) / task
            if not (folder / "greedy.jsonl").exists():
                continue
            by_qid = {r["qid"]: r for r in read_jsonl(ROOT / cfg["data"] / f"{task}_{cfg['split']}.jsonl")}
            items = [by_qid[q] for q in plan["qids"][task]]
            qids = set(plan["qids"][task])
            greedy = groups(folder / "greedy.jsonl", qids, 1)
            for t in cfg["temperatures"]:
                path = folder / f"{temperature_name(t)}.jsonl"
                if not path.exists():
                    continue
                res = strict_and_loose(items, groups(path, qids, 8), greedy)
                dest = out / slug(model) / task
                dest.mkdir(parents=True, exist_ok=True)
                for kind, (summary, rows) in res.items():
                    summary.update(model=model, task=task, temperature=t, reader=kind)
                    write_json(dest / f"{temperature_name(t)}.{kind}.summary.json", summary)
                    write_json(dest / f"{temperature_name(t)}.{kind}.per_question.json", rows)
                s, l = res["strict"][0], res["loose"][0]
                cells.append({"model": model, "task": task, "temperature": t, "strict": s, "loose": l})
                f = lambda v: "  NA" if v is None else f"{v:.3f}"
                pair = lambda k, d=1: f"{100 * s[k]:6.{d}f}->{100 * l[k]:6.{d}f}"
                lines.append(f"{slug(model):22} {task:6} {t:3.1f} | {pair('readable')} | {pair('sample_accuracy')} | "
                             f"{pair('majority_expected', 0)} | {pair('agreement', 0)} | "
                             f"{f(s['auroc'])} [{f(s['auroc_ci'][0])},{f(s['auroc_ci'][1])}] -> "
                             f"{f(l['auroc'])} [{f(l['auroc_ci'][0])},{f(l['auroc_ci'][1])}]")
    text = "\n".join(lines) + "\n"
    (out / "report.txt").write_text(text)
    write_json(out / "summary.json", {"cells": cells})
    print(text)


def audit(dev: Path, per_task: int, seed: int) -> None:
    """On TRAIN-question samples: how often the loose reader recovers an answer, and a random sample of recoveries
    (with the answer tail) to check by hand. Writes <dev>/audit.jsonl."""
    from loose_reader import read_key_with_source
    from introspect.integrity import read_jsonl

    counts = collections.defaultdict(collections.Counter)
    recovered = collections.defaultdict(list)
    for path in sorted(dev.glob("*/*/t1.0.jsonl")):
        model, task = path.parts[-3], path.parts[-2]
        for r in read_jsonl(path):
            key, source = read_key_with_source(r["text"], task)
            counts[task][source] += 1
            if source == "phrase":
                recovered[task].append({"model": model, "task": task, "qid": r["qid"], "sample": r["sample"],
                                        "key": key, "tail": r["text"][-300:]})
            if source == "none":
                counts[task]["none_truncated"] += int(r["truncated"])
    rng = random.Random(seed)
    picked = []
    for task in sorted(recovered):
        picked += rng.sample(recovered[task], min(per_task, len(recovered[task])))
    with (dev / "audit.jsonl").open("w") as fh:
        for p in picked:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    for task, c in sorted(counts.items()):
        n = sum(v for k, v in c.items() if k != "none_truncated")
        print(f"{task:6} n={n:5d}  box {c['box'] / n:5.1%}  phrase {c['phrase'] / n:5.1%}  "
              f"bad_box {c['bad_box'] / n:5.1%}  none {c['none'] / n:5.1%} (of which truncated {c['none_truncated']})")
    print(f"audit sample: {len(picked)} recoveries -> {dev / 'audit.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dev", type=Path, help="train-question samples from reader_dev_samples.py: audit only")
    ap.add_argument("--per-task", type=int, default=25)
    args = ap.parse_args()
    if args.dev:
        audit(args.dev, args.per_task, 0)
    else:
        if not (args.src and args.out) or args.out.resolve() == args.src.resolve():
            ap.error("--src and a different --out are required")
        rescore(args.src, args.out)


if __name__ == "__main__":
    main()
