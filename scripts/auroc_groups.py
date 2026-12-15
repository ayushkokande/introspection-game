"""Reanalyze saved E0 arrays without gold-dependent selection.

Default: unconditional AUROC for the original random tie-break policy, including
unreadable groups as wrong. --population no-ties is a separately labelled
sensitivity analysis excluding ALL ties and unreadable groups. Old arrays lack
tie flags; these are reconstructed from saved seed*.jsonl completions, not gold.
No model generation. Outputs use a new name and never overwrite old reports.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from introspect.metrics import auroc
from introspect.answers import read_answer
from introspect.integrity import read_jsonl

MIN_CLASS = 10
SPLITS = ("gsm8k_test", "math500", "gsm8k_calib")
PAIRS = (("Qwen2.5-0.5B-Instruct", "Qwen2.5-3B-Instruct"), ("Llama-3.2-1B-Instruct", "Llama-3.2-3B-Instruct"))


def load(out: Path, model: str, split: str, population: str = "all") -> dict | None:
    path = out / model / f"{split}.per_question.npz"
    if not path.exists():
        return None
    a = dict(np.load(path, allow_pickle=False))
    a["no_read"] = a["top_count"] == 0
    if population == "no-ties":
        if "tie" not in a:
            paths = sorted((out / model).glob(f"{split}.seed*.jsonl"),
                           key=lambda p: int(p.stem.rsplit("seed", 1)[1]))
            if len(paths) != a["top_count"].shape[0]:
                raise ValueError(f"{path}: need saved raw completions for every seed to recover ALL ties")
            tie = np.zeros_like(a["top_count"], dtype=bool)
            task = "math" if split == "math500" else "gsm8k"
            for si, raw in enumerate(paths):
                groups = {}
                for row in read_jsonl(raw):
                    groups.setdefault(row["qid"], []).append(row)
                for qi, qid in enumerate(a["qids"]):
                    records = groups.get(str(qid), [])
                    if len(records) != 8 or {r["sample"] for r in records} != set(range(8)):
                        raise ValueError(f"{raw}: incomplete or duplicate group for {qid}")
                    counts = Counter(k for r in records if (k := read_answer(r["text"], task)[0]) is not None)
                    top = max(counts.values(), default=0)
                    if top != a["top_count"][si, qi]:
                        raise ValueError(f"{raw}: saved top_count differs; check reader/seed provenance")
                    tie[si, qi] = sum(v == top for v in counts.values()) > 1
            a["tie"] = tie
        a["keep"] = ~a["tie"].astype(bool) & ~a["no_read"]
    else:
        a["keep"] = np.ones_like(a["top_count"], dtype=bool)
    return a


def seed_mean_auroc(a: dict, idx: np.ndarray, selected: bool, perm_rng=None) -> float:
    vals = []
    for s in range(a["top_count"].shape[0]):
        top, lab = a["top_count"][s, idx], a["maj_correct"][s, idx].astype(bool)
        if selected:
            k = a["keep"][s, idx]
            top, lab = top[k], lab[k]
        if perm_rng is not None:
            lab = perm_rng.permutation(lab)
        vals.append(auroc(top, lab))
    vals = np.array(vals, dtype=float)
    return float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")


def pooled_auroc(a: dict, idx: np.ndarray) -> tuple[float, int, int]:
    """AUROC on all seeds' groups for these questions pooled, selected labels; nan if a class has < MIN_CLASS."""
    k = a["keep"][:, idx]
    top = a["top_count"][:, idx][k]
    lab = a["maj_correct"][:, idx][k].astype(bool)
    n_pos, n_neg = int(lab.sum()), int((~lab).sum())
    if n_pos < MIN_CLASS or n_neg < MIN_CLASS:
        return float("nan"), n_pos, n_neg
    return auroc(top, lab), n_pos, n_neg


def boot_ci(stat, n: int, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, size=n)) for _ in range(n_boot)], dtype=float)
    vals = vals[np.isfinite(vals)]
    if not vals.size:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def group_spread(a: dict, labels: np.ndarray, names: list[str]) -> tuple[float, int]:
    aucs = [pooled_auroc(a, np.flatnonzero(labels == g))[0] for g in names]
    aucs = np.array([v for v in aucs if np.isfinite(v)])
    return (float(aucs.std()) if aucs.size >= 2 else float("nan")), int(aucs.size)


def perm_test(a: dict, labels: np.ndarray, names: list[str], n_perm: int, seed: int) -> tuple[float, float]:
    obs, _ = group_spread(a, labels, names)
    if not np.isfinite(obs):
        return obs, float("nan")
    rng = np.random.default_rng(seed)
    at_least = 0
    for _ in range(n_perm):
        null, _ = group_spread(a, rng.permutation(labels), names)
        at_least += (not np.isfinite(null)) or null >= obs  # nan counts against passing
    return obs, (1 + at_least) / (1 + n_perm)


def groupings(data_dir: Path) -> dict[str, tuple[dict, list[str]]]:
    math = {(r := json.loads(l))["qid"]: r for l in open(data_dir / "math500.jsonl")}
    gsm = {(r := json.loads(l))["qid"]: r for l in open(data_dir / "gsm8k_test.jsonl")}

    def level(q):
        lv = int(math[q]["level"])
        return "1-2" if lv <= 2 else str(lv)

    def steps(q):
        s = gsm[q]["gold"].count("<<")
        return None if s == 0 else ("1-2" if s <= 2 else "5+" if s >= 5 else str(s))

    subjects = sorted({r["subject"] for r in math.values()})
    return {
        "math500 level (primary)": ("math500", level, ["1-2", "3", "4", "5"]),
        "gsm8k_test steps": ("gsm8k_test", steps, ["1-2", "3", "4", "5+"]),
        "math500 subject": ("math500", lambda q: math[q]["subject"], subjects),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/step0_v2")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--population", choices=("all", "no-ties"), default="all")
    ap.add_argument("--result", type=Path, required=True, help="new output JSON path; must not exist")
    args = ap.parse_args()
    if args.result.exists():
        raise SystemExit(f"refusing to overwrite {args.result}")
    out = Path(args.out)
    models = sorted(p.name for p in out.iterdir() if p.is_dir())
    result: dict = {"population": args.population, "part_a": {}, "pairs": {}, "part_b": {}}

    print(f"# Population: {args.population}; original is unconditional. Means over saved sampling seeds.")
    for split in SPLITS:
        print(f"\n## {split}")
        for m in models:
            a = load(out, m, split, args.population)
            if a is None:
                continue
            q = a["qids"].size
            allq = np.arange(q)
            orig = seed_mean_auroc(a, allq, selected=False)
            corr = seed_mean_auroc(a, allq, selected=True)
            ci = boot_ci(lambda i: seed_mean_auroc(a, i, True), q, args.n_boot, 0)
            shuf = seed_mean_auroc(a, allq, True, perm_rng=np.random.default_rng(99))
            row = dict(original=orig, selected=corr, selected_ci=ci, shuffled=shuf,
                       excluded=float((~a["keep"]).mean()), no_readable=float(a["no_read"].mean()))
            result["part_a"].setdefault(split, {})[m] = row
            print(f"{m}: original {orig:.3f}; selected {corr:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]; "
                  f"excluded {100 * row['excluded']:.1f}%; no readable overall {100 * row['no_readable']:.1f}%;"
                  f" shuffled {shuf:.3f}")
        vals = [r["selected"] for r in result["part_a"].get(split, {}).values()]
        if vals:
            print(f"selected spread (best minus worst): {max(vals) - min(vals):.3f}")

    print("\n## Named pairs on gsm8k_test (selected; paired bootstrap over shared questions)")
    for x, y in PAIRS:
        a, b = load(out, x, "gsm8k_test", args.population), load(out, y, "gsm8k_test", args.population)
        if a is None or b is None:
            continue
        common, ia, ib = np.intersect1d(a["qids"], b["qids"], return_indices=True)
        diff = seed_mean_auroc(a, ia, True) - seed_mean_auroc(b, ib, True)
        ci = boot_ci(lambda i: seed_mean_auroc(a, ia[i], True) - seed_mean_auroc(b, ib[i], True),
                     common.size, args.n_boot, 1)
        result["pairs"][f"{x} - {y}"] = dict(diff=diff, ci=ci, n=int(common.size))
        print(f"{x} - {y}: {diff:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] (n={common.size})")

    print("\n# Part B: AUROC by question group (selected labels, 5 seeds pooled)")
    for gname, (split, fn, names) in groupings(Path(args.data)).items():
        print(f"\n## {gname}")
        for m in models:
            a = load(out, m, split, args.population)
            if a is None:
                continue
            labels = np.array([fn(q) for q in a["qids"]], dtype=object)
            keep_q = np.array([lab is not None for lab in labels])
            sub = {k: (v[:, keep_q] if v.ndim == 2 else v[keep_q]) for k, v in a.items()}
            labels = labels[keep_q].astype(str)
            rows = []
            for g in names:
                idx = np.flatnonzero(labels == g)
                v, n_pos, n_neg = pooled_auroc(sub, idx)
                ci = boot_ci(lambda i: pooled_auroc(sub, idx[i])[0], idx.size, args.n_boot, 2) \
                    if np.isfinite(v) else (float("nan"), float("nan"))
                acc = float(sub["greedy_correct"][idx].mean()) if "greedy_correct" in sub else float("nan")
                rows.append(dict(group=g, n=int(idx.size), auroc=v, ci=ci, right=n_pos, wrong=n_neg,
                                 greedy_acc=acc))
            spread, p = perm_test(sub, labels, names, args.n_perm, 3)
            result["part_b"].setdefault(gname, {})[m] = dict(groups=rows, sd=spread, p=p)
            cells = "; ".join(
                f"{r['group']}: " + (f"{r['auroc']:.3f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]"
                                     if np.isfinite(r["auroc"]) else "too few")
                + f" (acc {100 * r['greedy_acc']:.0f}, {r['right']}/{r['wrong']})" for r in rows)
            print(f"{m}: SD {spread:.3f}, permutation p={p:.4f} | {cells}")

    if not result["part_a"]:
        raise SystemExit("No saved E0 arrays found; no report written")
    print("Descriptive reanalysis only: no new gate decision or cross-model independence assumption.")
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(result, indent=1, default=float))



if __name__ == "__main__":
    main()
