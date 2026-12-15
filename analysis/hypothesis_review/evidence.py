"""Read project files from the repository root and write review tables to results/."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import t

REVIEW = Path(__file__).resolve().parent
assert REVIEW.parents[1] == Path.cwd(), "Run from the repository root"
OUT = REVIEW / "results"
sys.path[:0] = ["src", "scripts"]
R = Path("runs")
RL = R / "arc_formats_rl_v1_ginkgo"
S1 = R / "arc_formats_v1_ginkgo"
E3 = R / "agreement_sweep_v1"
D = Path("data/arc_formats_v1")
RD = Path("data/review_v1")
MODEL = "Qwen2.5-1.5B-Instruct"
TASKS = ("arcyn", "arc2", "arc4")
NBOOT, RNG = 2000, 0  # match scripts/arc_rl_report.py
GPU_HOURS = 0  # file reads, NumPy/SciPy and CPU checkpoint checks only


def load(p):
    return json.loads(Path(p).read_text())


def lines(p):
    return [json.loads(line) for line in Path(p).read_text().split("\n") if line.strip()]


def index(rows):
    by_id = {r["qid"]: r for r in rows}
    assert len(by_id) == len(rows) and rows
    return by_id


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(name, obj):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda v: v.item()) + "\n")


def table(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def stats(v):
    """One estimate per matched seed. Two-sided 95% t interval conditional on questions."""
    v = np.atleast_1d(np.asarray(v, float))
    m = float(v.mean())
    out = dict(n=len(v), mean=m, sd="not found", t_low="not found", t_high="not found")
    if len(v) > 1:
        sd = v.std(ddof=1)
        h = t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))
        out.update(sd=sd, t_low=m - h, t_high=m + h)
    return out


def qci(x):
    """Question bootstrap, all seeds kept together and arms paired."""
    x = np.asarray(x, float)
    assert x.ndim == 1
    idx = np.random.default_rng(RNG).integers(len(x), size=(NBOOT, len(x)))
    return np.percentile(x[idx].mean(axis=1), [2.5, 97.5])


def effect(a):
    a = np.atleast_2d(np.asarray(a, float))
    lo, hi = qci(a.mean(axis=0))
    return dict(
        **stats(a.mean(axis=1)),
        q_low=lo,
        q_high=hi,
        questions=a.shape[1],
        positive=int((a.mean(axis=1) > 0).sum()),
        per_seed=" ".join(f"{x:.8f}" for x in a.mean(axis=1)),
    )


def top(keys):
    c = Counter(k for k in keys if k is not None)
    key, n = c.most_common(1)[0] if c else (None, 0)
    return key, n / len(keys)


def training_dirs():
    return [p.parent for p in sorted(R.rglob("args.json"))]


def inventory():
    rows = []
    for d in training_dirs():
        a = load(d / "args.json")
        log = lines(d / "train_log.jsonl")
        rec = dict(path=str(d), **{k: v for k, v in a.items() if k not in ("cmd", "out")})
        rec.update(
            completed_steps=len(log),
            post_seed="0" if (d / "post/t1_s0.jsonl").exists() else "not found",
            ckpt=(d / "ckpt.pt").exists(),
            lora=(d / "lora.pt").exists(),
            torch=load(d / "provenance.json")["packages"]["torch"],
        )
        rows.append(rec)
    table("training.csv", rows)
    passes = []
    for p in sorted(R.rglob("*.meta.json")):
        m = load(p)
        raw = p.with_name(p.name.replace(".meta.json", ".jsonl"))
        rec = dict(
            path=str(raw),
            seed=m["seed"],
            batch=m["batch_prompts"],
            **m["decoding"],
            rows=len(lines(raw)),
            target=m["n_items"],
        )
        passes.append(rec)
    table("passes.csv", passes)
    counts = Counter(str(Path(r["path"]).parts[1]) for r in rows)
    dump(
        "inventory.json",
        dict(
            gpu_hours=GPU_HOURS,
            bootstrap_draws=NBOOT,
            seed=RNG,
            interval_percent=95,
            training_dirs=counts,
            train_records=len(rows),
            arc_post=sum(r["post_seed"] == "0" for r in rows),
            dev_only_pilots=sum(r["completed_steps"] == 64 for r in rows),
            other_post_bases=len(list(RL.glob("base-*/post"))),
            validations=sum(r["completed_steps"] == 4 for r in rows),
            E4_greedy_bases=len(list(RL.glob("base-*/eval_base.jsonl"))),
            sampling_by_root=Counter(Path(r["path"]).parts[1] for r in passes if r["do_sample"]),
            e0_dev={str(p): len(lines(p)) for p in R.glob("step0_dev/*/gsm8k_dev.*.jsonl")},
            python=sys.version.split()[0],
            numpy=np.__version__,
        ),
    )


if __name__ == "__main__":
    inventory()
