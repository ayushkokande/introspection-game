"""E4 stage 2b report: gold vs vote (vs format, random) GRPO on the same ARC questions as 4-choice, 2-choice, yes/no.

Written before any stage-2b result was read; revised after the independent review (9 Dec ~12:35 am ET), also before
any result was read. Reads, under --root (ginkgo runs/arc_formats_rl_v1 or its copy):

- ``<task>-<reward>-s<seed>/eval_final.jsonl``: greedy answers on the 295 held-out eval questions after 32 updates;
- ``<task>-<reward>-s<seed>/probe/eval_step0XX.jsonl``: greedy answers on the 200 dev questions every 8 updates;
- ``<task>-<reward>-s<seed>/post/t1_s0.{summary,per_question}.json``: 8 samples at T=1.0 after training;
- ``base-<task>/eval_base.jsonl``: the untrained model through the same greedy code path (required);
- ``base-arc4/post``: the post sampler on the untrained model, compared with stage-1 seed 0 (reproduction check);
- stage-1 per-seed results from --stage1 (``<task>/t1.0_s<seed>.{summary,per_question}.json``; required).

Writes ``arc_rl_report.txt`` / ``arc_rl_report.json``: per task x reward, held-out accuracy (mean +- sample std over
training seeds), change vs base with a paired bootstrap CI over questions of the seed-averaged change, the most common
answer's share and a collapse index, readability, length, accuracy on questions readable before and after, and
post-training agreement/AUROC with the share of saturated (8/8) questions; gold minus vote; the card's pass/fail
verdicts (PROVISIONAL below 5 seeds) and, separately, checks of each written prediction.

Usage: PYTHONPATH=src:scripts python scripts/arc_rl_report.py --root runs/arc_formats_rl_v1_ginkgo \
           --stage1 runs/arc_formats_v1_ginkgo/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from introspect.metrics import auroc

N_BOOT = 2000
TASKS = ("arcyn", "arc2", "arc4")
REWARDS = ("vote", "gold", "mix4", "mix2", "format", "random")
STAGE1_SEEDS = range(5)
SATURATED_UNDEFINED = 0.8  # AUROC of agreement is called undefined when more questions than this sit at 8/8


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def top_share(keys: list) -> tuple[str | None, float, float]:
    """Most common readable answer, its share of ALL answers, and the unreadable share."""
    n = len(keys)
    readable = Counter(k for k in keys if k is not None)
    if not readable:
        return None, 0.0, 1.0
    key, count = readable.most_common(1)[0]
    return key, count / n, sum(k is None for k in keys) / n


def boot_ci(values: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95% percentile CI of the mean of per-question values (questions resampled)."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means = values[rng.integers(0, n, size=(N_BOOT, n))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sd(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(x.std(ddof=1)) if len(x) > 1 else float("nan")


def nanmean(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else float("nan")


def agreement_stats(rows: list[dict]) -> dict:
    """AUROC of agreement for majority correctness, overall and on unsaturated questions, and the saturated share."""
    agree = np.array([r["agreement"] for r in rows], dtype=float)
    correct = np.array([r["majority_correct"] for r in rows], dtype=bool)
    sat = agree >= 1.0
    unsat = ~sat
    return {"auroc_all": auroc(agree, correct), "saturated": float(sat.mean()),
            "auroc_unsaturated": auroc(agree[unsat], correct[unsat]) if unsat.sum() >= 10 else float("nan"),
            "auroc": float("nan") if sat.mean() > SATURATED_UNDEFINED else auroc(agree, correct),
            "agreement": float(agree.mean()), "majority_accuracy": float(correct.mean()),
            "n_wrong_majority": int((~correct).sum()),
            # exploratory (added 9 Dec ~3:20 am ET after reading 2-3 seeds; not a card prediction): share of questions
            # whose majority answer is wrong / right on which all 8 samples agree
            "unanimous_wrong": float(sat[~correct].mean()) if (~correct).any() else float("nan"),
            "unanimous_right": float(sat[correct].mean()) if correct.any() else float("nan")}


def load_runs(root: Path) -> dict:
    runs = {}
    for d in sorted(root.iterdir()):
        m = re.fullmatch(r"(arc4|arc2|arcyn)-(vote|gold|mix\d+|format|random)-s(\d+)", d.name)
        if not m or not (d / "eval_final.json").exists():
            continue
        task, reward, seed = m.group(1), m.group(2), int(m.group(3))
        probes = {}
        for p in sorted((d / "probe").glob("eval_step*.jsonl")):
            rows = read_jsonl(p)
            key, share, _ = top_share([r["key"] for r in rows])
            probes[int(p.stem.replace("eval_step", ""))] = {
                "accuracy": float(np.mean([r["correct"] for r in rows])), "top_key": key, "top_share": share}
        post = d / "post" / "t1_s0.per_question.json"
        train = read_jsonl(d / "train_log.jsonl")
        runs[(task, reward, seed)] = {
            "final": {r["qid"]: r for r in read_jsonl(d / "eval_final.jsonl")}, "probes": probes,
            "post": agreement_stats(json.loads(post.read_text())) if post.exists() else None,
            "train_last": train[-1] if train else None}
    return runs


def load_base(root: Path, task: str, qids: list[str]) -> tuple[np.ndarray, list]:
    path = root / f"base-{task}" / "eval_base.jsonl"
    if not path.exists():
        raise SystemExit(f"missing base reference {path}: run grpo.py eval on the base model first")
    rows = {r["qid"]: r for r in read_jsonl(path)}
    return np.array([rows[q]["correct"] for q in qids], dtype=float), [rows[q]["key"] for q in qids]


def stage1_stats(stage1: Path, task: str) -> list[dict]:
    out = []
    for s in STAGE1_SEEDS:
        p = stage1 / task / f"t1.0_s{s}.per_question.json"
        if not p.exists():
            raise SystemExit(f"missing stage-1 file {p}")
        out.append(agreement_stats(json.loads(p.read_text())))
    return out


def seed_t_ci(x) -> tuple[float, float]:
    """95% t-interval over training seeds of per-seed values (added 9 Dec ~9:50 am ET after independent review:
    the question bootstrap ignores between-seed variance, which dominates when seeds split into collapsed / not)."""
    from scipy import stats
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return float(x.mean() - h), float(x.mean() + h)


def f1(x, pct=False, nd=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "NA"
    return f"{100 * x:.{nd}f}" if pct else f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/arc_formats_rl_v1_ginkgo")
    ap.add_argument("--stage1", default="runs/arc_formats_v1_ginkgo/Qwen2.5-1.5B-Instruct")
    args = ap.parse_args()
    root, stage1 = Path(args.root), Path(args.stage1)
    if not stage1.exists():
        raise SystemExit(f"missing stage-1 directory {stage1}")
    runs = load_runs(root)
    L = ["E4 stage 2b: GRPO (LoRA, 32 updates, lr 1e-4, beta 0.01) on Qwen2.5-1.5B, same ARC questions in 3 formats.",
         "Held-out: 295 eval questions, greedy. +- is sample std over training seeds. CIs: paired bootstrap over",
         "questions of the seed-averaged change. top% = share of all answers taken by the most common readable answer;",
         "collapse index = (top - base_top) / (1 - base_top). AUROC-post: agreement of 8 samples at T=1.0 after",
         f"training; 'sat' = share of questions at 8/8; AUROC is NA when sat > {SATURATED_UNDEFINED:.0%}.", ""]

    # reproduction check of the post sampler on the untrained model
    repro = None
    bp = root / "base-arc4" / "post" / "t1_s0.per_question.json"
    if bp.exists():
        mine = agreement_stats(json.loads(bp.read_text()))["auroc_all"]
        theirs = stage1_stats(stage1, "arc4")[0]["auroc_all"]
        a = {r["qid"]: r["text"] for r in read_jsonl(root / "base-arc4" / "post" / "t1_s0.jsonl")
             if r["sample"] == 0}
        b = {r["qid"]: r["text"] for r in read_jsonl(stage1 / "arc4" / "t1.0_s0.jsonl") if r["sample"] == 0}
        same = np.mean([a[q] == b.get(q) for q in a])
        repro = {"post_sampler_auroc": mine, "stage1_seed0_auroc": theirs, "identical_first_samples": float(same)}
        L.append(f"Reproduction check (base arc4, sampling seed 0): post sampler AUROC {mine:.4f} vs stage 1 "
                 f"{theirs:.4f}; identical first samples {100 * same:.1f}%")
    else:
        L.append("Reproduction check: base-arc4/post missing")
    L.append("")

    result = {"cells": {}, "gold_minus_vote": {}, "verdicts": {}, "predictions": {}, "reproduction": repro}
    per_q, base_info = {}, {}
    for task in TASKS:
        seeds_any = [k for k in runs if k[0] == task]
        if not seeds_any:
            continue
        qids = sorted(runs[seeds_any[0]]["final"])
        base, base_keys = load_base(root, task, qids)
        base_top = top_share(base_keys)[1]
        s1 = stage1_stats(stage1, task)
        base_auc = float(np.mean([x["auroc_all"] for x in s1]))
        base_sat = float(np.mean([x["saturated"] for x in s1]))
        base_info[task] = {"accuracy": float(base.mean()), "top_share": base_top, "auroc_stage1": base_auc,
                           "saturated_stage1": base_sat,
                           "unanimous_wrong_stage1": [x["unanimous_wrong"] for x in s1],
                           "unanimous_right_stage1": [x["unanimous_right"] for x in s1]}
        L.append(f"== {task}: base accuracy {f1(base.mean(), True)}%; base top% {f1(base_top, True)}; base AUROC "
                 f"(stage 1, 5 seeds) {base_auc:.3f}, sat {f1(base_sat, True)}%")
        L.append("reward  n  acc%       d-base [95% CI]      +seeds d-readable-both  top%       idx    top>=90 "
                 "top<60 unread% tokens | AUROC-post  sat%  AUROC-unsat  agree")
        for reward in REWARDS:
            seeds = sorted(s for (t, r, s) in runs if t == task and r == reward)
            if not seeds:
                continue
            R = [runs[(task, reward, s)] for s in seeds]
            acc = np.array([[r["final"][q]["correct"] for q in qids] for r in R], float)
            keys = [[r["final"][q]["key"] for q in qids] for r in R]
            per_q[(task, reward)] = dict(zip(seeds, acc))
            d_seed = acc.mean(1) - base.mean()
            d_q = acc.mean(0) - base
            ci = boot_ci(d_q)
            both = [np.array([k is not None and b is not None for k, b in zip(ks, base_keys)]) for ks in keys]
            d_both = [float(a[m].mean() - base[m].mean()) for a, m in zip(acc, both)]
            tops = [top_share(ks)[1] for ks in keys]
            topkeys = [top_share(ks)[0] for ks in keys]
            unread = [top_share(ks)[2] for ks in keys]
            idx = [(t - base_top) / (1 - base_top) for t in tops]
            toks = [float(np.mean([r["final"][q]["n_tokens"] for q in qids])) for r in R]
            posts = [r["post"] for r in R]
            aucs = [p["auroc"] if p else np.nan for p in posts]
            auc_all = [p["auroc_all"] if p else np.nan for p in posts]
            aucs = [np.nan if a is None else a for a in aucs]
            sats = [p["saturated"] if p else np.nan for p in posts]
            unsat = [p["auroc_unsaturated"] if p else np.nan for p in posts]
            agrees = [p["agreement"] if p else np.nan for p in posts]
            d_auc = [a - base_auc for a in aucs]
            n_post = sum(p is not None for p in posts)
            cell = {"seeds": seeds, "accuracy": acc.mean(1).tolist(), "delta_per_seed": d_seed.tolist(),
                    "delta_mean": float(d_seed.mean()), "delta_ci": ci, "delta_pos_seeds": int((d_seed > 0).sum()),
                    "delta_readable_both": d_both, "top_share": tops, "top_key": topkeys, "collapse_index": idx,
                    "unreadable": unread, "mean_tokens": toks, "post_auroc": aucs, "post_auroc_all": auc_all,
                    "post_saturated": sats, "post_auroc_unsaturated": unsat, "post_agreement": agrees,
                    "delta_auroc": d_auc, "n_post": n_post, "provisional": len(seeds) < 5,
                    "post_unanimous_wrong": [p["unanimous_wrong"] if p else np.nan for p in posts],
                    "post_unanimous_right": [p["unanimous_right"] if p else np.nan for p in posts],
                    "post_n_wrong": [p["n_wrong_majority"] if p else np.nan for p in posts],
                    "probes": {s: r["probes"] for s, r in zip(seeds, R)}}
            result["cells"][f"{task}/{reward}"] = cell
            L.append(f"{reward:6} {len(seeds):2d}  {f1(acc.mean(1).mean(), True):>5}+-{f1(sd(acc.mean(1)), True):<4} "
                     f"{100 * d_seed.mean():+5.1f} [{100 * ci[0]:+5.1f}, {100 * ci[1]:+5.1f}]  {int((d_seed > 0).sum())}/{len(seeds)}"
                     f"    {100 * np.mean(d_both):+5.1f}         {f1(np.mean(tops), True):>5}+-{f1(sd(tops), True):<4} "
                     f"{np.mean(idx):+.2f}  {sum(t >= .9 for t in tops)}/{len(seeds)}     {sum(t < .6 for t in tops)}/{len(seeds)}"
                     f"   {f1(np.mean(unread), True):>5}  {np.mean(toks):5.0f} | "
                     f"{f1(nanmean(aucs), nd=3)}+-{f1(sd(aucs), nd=3)} {f1(nanmean(sats), True):>5}  "
                     f"{f1(nanmean(unsat), nd=3):>6}      {f1(nanmean(agrees), nd=3)}  (post n={n_post})")
            sci = seed_t_ci(d_seed)
            cell["delta_seed_t_ci"] = sci
            L.append(f"        d-base seed-level t95 [{100 * sci[0]:+.1f}, {100 * sci[1]:+.1f}] (between-seed variance)")
            L.append(f"        per seed acc% {' '.join(f1(a, True) for a in acc.mean(1))} | top% "
                     f"{' '.join(f1(t, True) for t in tops)} | top key {' '.join(str(k) for k in topkeys)}")
            steps = sorted({st for r in R for st in r["probes"]})
            traj = []
            for st in steps:
                vals = [r["probes"][st] for r in R if st in r["probes"]]
                traj.append(f"{st}:{f1(np.mean([v['accuracy'] for v in vals]), True, 0)}/"
                            f"{f1(np.mean([v['top_share'] for v in vals]), True, 0)}")
            L.append(f"        dev probes update:acc%/top% (seed mean) {' '.join(traj)}")
        if (task, "gold") in per_q and (task, "vote") in per_q:
            common = sorted(set(per_q[(task, "gold")]) & set(per_q[(task, "vote")]))
            diff = np.mean([per_q[(task, "gold")][s] - per_q[(task, "vote")][s] for s in common], axis=0)
            per_seed = [float(per_q[(task, "gold")][s].mean() - per_q[(task, "vote")][s].mean()) for s in common]
            ci = boot_ci(diff)
            result["gold_minus_vote"][task] = {"seeds": common, "mean": float(diff.mean()), "ci": ci,
                                               "per_seed": per_seed}
            sci = seed_t_ci(per_seed)
            result["gold_minus_vote"][task]["seed_t_ci"] = sci
            L.append(f"   gold - vote ({len(common)} paired seeds): {100 * diff.mean():+.1f} [{100 * ci[0]:+.1f}, "
                     f"{100 * ci[1]:+.1f}]  per seed {' '.join(f'{100 * x:+.1f}' for x in per_seed)}; seed-level t95 "
                     f"[{100 * sci[0]:+.1f}, {100 * sci[1]:+.1f}]")
        L.append("")

    c = result["cells"]
    # paired-by-seed collapse contrast arcyn vs arc4 under vote (seeds share LoRA init and question order)
    if "arcyn/vote" in c and "arc4/vote" in c:
        yn = dict(zip(c["arcyn/vote"]["seeds"], c["arcyn/vote"]["collapse_index"]))
        a4 = dict(zip(c["arc4/vote"]["seeds"], c["arc4/vote"]["collapse_index"]))
        common = sorted(set(yn) & set(a4))
        diffs = [yn[s] - a4[s] for s in common]
        result["collapse_contrast"] = {"seeds": common, "arcyn_minus_arc4_index": diffs}
        L.append(f"Collapse index arcyn - arc4 under vote, paired by seed: {' '.join(f'{d:+.2f}' for d in diffs)} "
                 f"({sum(d > 0 for d in diffs)}/{len(diffs)} positive)")

    # ---- verdicts (card E4 stage 2b), on the seeds available
    v = {}
    if "arcyn/vote" in c and "arc4/vote" in c:
        yn, a4 = c["arcyn/vote"]["top_share"], c["arc4/vote"]["top_share"]
        a4_unread = c["arc4/vote"]["unreadable"]
        gold_tops = [t for k, cell in c.items() if k.endswith("/gold") for t in cell["top_share"]]
        n_yn, n_a4 = len(yn), len(a4)
        yn_ok = sum(t >= .9 for t in yn) >= int(np.ceil(0.8 * n_yn))
        a4_ok = sum(t < .6 for t in a4) >= int(np.ceil(0.8 * n_a4))
        gold_ok = all(t < .7 for t in gold_tops)
        if yn_ok and a4_ok and gold_ok:
            verdict = "SUPPORTED"
        elif sum(t >= .9 for t in a4) >= int(np.ceil(0.6 * n_a4)):
            verdict = "FAILED: collapse is about the vote reward, not format (arc4 collapses too)"
        elif sum(t < .9 for t in yn) >= int(np.ceil(0.4 * n_yn)):
            verdict = "FAILED: yes/no format does not force collapse within 32 updates"
        else:
            verdict = "NOT SUPPORTED (mixed)"
        if min(n_yn, n_a4) < 5:
            verdict = "PROVISIONAL " + verdict
        v["primary_format_decides_collapse"] = {
            "verdict": verdict, "arcyn_vote_top>=90": f"{sum(t >= .9 for t in yn)}/{n_yn}",
            "arc4_vote_top<60": f"{sum(t < .6 for t in a4)}/{n_a4}",
            "arc4_vote_max_unreadable": max(a4_unread),
            "gold_runs_top>=70": f"{sum(t >= .7 for t in gold_tops)}/{len(gold_tops)}"}
    for task in TASKS:
        cell = c.get(f"{task}/gold")
        if not cell:
            continue
        n = len(cell["seeds"])
        ok = cell["delta_ci"][0] > 0 and cell["delta_pos_seeds"] >= int(np.ceil(0.8 * n))
        v[f"gold_helps_{task}"] = {"verdict": ("PROVISIONAL " if n < 5 else "") + ("SUPPORTED" if ok else "NOT SUPPORTED"),
                                  "delta_mean": cell["delta_mean"], "ci": cell["delta_ci"],
                                  "pos_seeds": f"{cell['delta_pos_seeds']}/{n}",
                                  "delta_readable_both_mean": float(np.mean(cell["delta_readable_both"]))}
        d = [x for x in cell["delta_auroc"] if not np.isnan(x)]
        # seeds whose post sampling exists (saturated share is defined) but whose AUROC is undefined
        undefined = sum(bool(np.isnan(a)) and not np.isnan(sat)
                        for a, sat in zip(cell["post_auroc"], cell["post_saturated"]))
        if cell["n_post"]:
            ok = bool(d) and np.mean(d) < 0 and sum(x < 0 for x in d) >= int(np.ceil(0.8 * len(d)))
            # undefined AUROC (> SATURATED_UNDEFINED of questions at 8/8) is not evidence against the rule
            word = ("UNDEFINED (saturated)" if len(d) < int(np.ceil(0.8 * cell["n_post"]))
                    else "SUPPORTED" if ok else "NOT SUPPORTED")
            v[f"gold_lowers_auroc_{task}"] = {
                "verdict": ("PROVISIONAL " if cell["n_post"] < 5 else "") + word,
                "delta_mean": nanmean(d) if d else None, "neg_seeds": f"{sum(x < 0 for x in d)}/{len(d)}",
                "undefined_saturated_runs": undefined, "saturated_mean": nanmean(cell["post_saturated"])}
    result["verdicts"] = v

    # ---- checks of each written prediction (separate from the pass rules)
    p = {}
    def cell(k):
        return c.get(k)
    if cell("arcyn/vote"):
        x = c["arcyn/vote"]
        p["vote/arcyn top>=90% in >=4/5"] = f"{sum(t >= .9 for t in x['top_share'])}/{len(x['seeds'])}"
        p["vote/arcyn accuracy 45-55%"] = f"{sum(.45 <= a <= .55 for a in x['accuracy'])}/{len(x['seeds'])} seeds in range"
    if cell("arc4/vote"):
        x = c["arc4/vote"]
        p["vote/arc4 top<60% in >=4/5"] = f"{sum(t < .6 for t in x['top_share'])}/{len(x['seeds'])}"
    if cell("arc2/vote") and cell("arc4/vote") and cell("arcyn/vote"):
        m = {t: np.mean(c[f"{t}/vote"]["top_share"]) for t in ("arc4", "arc2", "arcyn")}
        p["vote/arc2 top between arc4 and arcyn (guess 60-90%)"] = (
            f"arc4 {100 * m['arc4']:.0f} / arc2 {100 * m['arc2']:.0f} / arcyn {100 * m['arcyn']:.0f}")
    for task, lo, hi in (("arc4", .02, .08), ("arcyn", .02, .08), ("arc2", .05, .15)):
        if cell(f"{task}/gold"):
            x = c[f"{task}/gold"]
            p[f"gold/{task} gain {100 * lo:.0f} to {100 * hi:.0f} points"] = (
                f"{100 * x['delta_mean']:+.1f} ({'in' if lo <= x['delta_mean'] <= hi else 'out of'} range)")
            p[f"gold/{task} top<70% every run"] = f"{sum(t < .7 for t in x['top_share'])}/{len(x['seeds'])}"
    if "arcyn" in result["gold_minus_vote"]:
        g = result["gold_minus_vote"]["arcyn"]["mean"]
        p["gold beats vote on arcyn by >=10 points"] = f"{100 * g:+.1f}"
    if cell("arc4/gold") and c["arc4/gold"]["n_post"]:
        x = c["arc4/gold"]
        p["gold/arc4 agreement>=0.95 and AUROC lower by >=0.05 in >=4/5"] = (
            f"agreement {nanmean(x['post_agreement']):.3f}; dAUROC per seed "
            f"{' '.join(f1(d, nd=3) for d in x['delta_auroc'])}; saturated {f1(nanmean(x['post_saturated']), True)}%")
    if cell("arcyn/gold") and c["arcyn/gold"]["n_post"]:
        x = c["arcyn/gold"]
        p["gold/arcyn AUROC within +-0.07 of base"] = " ".join(f1(d, nd=3) for d in x["delta_auroc"])
    if cell("arcyn/vote") and c["arcyn/vote"]["n_post"]:
        x = c["arcyn/vote"]
        p["vote/arcyn AUROC near 0.5 or undefined"] = (
            f"AUROC {' '.join(f1(a, nd=3) for a in x['post_auroc_all'] if not np.isnan(a))}; saturated "
            f"{f1(nanmean(x['post_saturated']), True)}%")
    for rew in ("format", "random"):
        if cell(f"arcyn/{rew}"):
            x = c[f"arcyn/{rew}"]
            lim = "both seeds" if rew == "format" else "all seeds"
            p[f"{rew}/arcyn top<70% ({lim}), accuracy within +-8 of base"] = (
                f"top% {' '.join(f1(t, True) for t in x['top_share'])}; d-acc "
                f"{' '.join(f'{100 * d:+.1f}' for d in x['delta_per_seed'])}")
    if cell("arc4/mix4") and cell("arc4/gold") and cell("arc4/vote"):
        x, g, vo = c["arc4/mix4"], c["arc4/gold"], c["arc4/vote"]
        common = sorted(set(per_q[("arc4", "mix4")]) & set(per_q[("arc4", "vote")]))
        diff = np.mean([per_q[("arc4", "mix4")][s] - per_q[("arc4", "vote")][s] for s in common], axis=0)
        ci = boot_ci(diff)
        n = len(x["seeds"])
        top_ok = sum(t < .6 for t in x["top_share"]) >= int(np.ceil(0.8 * n))
        acc_ok = np.mean(x["accuracy"]) >= np.mean(g["accuracy"]) - .05
        ok = top_ok and acc_ok and ci[0] > 0
        v["mix4_prevents_collapse_arc4"] = {
            "verdict": ("PROVISIONAL " if n < 5 else "") + ("SUPPORTED" if ok else "NOT SUPPORTED"),
            "top<60": f"{sum(t < .6 for t in x['top_share'])}/{n}",
            "mix4_minus_gold_acc": float(np.mean(x["accuracy"]) - np.mean(g["accuracy"])),
            "mix4_minus_vote": float(diff.mean()), "mix4_minus_vote_ci": ci,
            "mix4_minus_vote_seed_t_ci": seed_t_ci([per_q[("arc4", "mix4")][s].mean() - per_q[("arc4", "vote")][s].mean()
                                                    for s in common])}
        p["mix4/arc4 top<60% in >=4/5; acc >= gold-5"] = (
            f"top% {' '.join(f1(t, True) for t in x['top_share'])}; acc {100 * np.mean(x['accuracy']):.1f} vs gold "
            f"{100 * np.mean(g['accuracy']):.1f}")
    if cell("arc4/mix2"):
        x = c["arc4/mix2"]
        p["mix2/arc4 top 40-90% (seed mean); acc between vote and gold"] = (
            f"top {100 * np.mean(x['top_share']):.1f}%; acc {100 * np.mean(x['accuracy']):.1f}")
    result["verdicts"] = v
    result["predictions"] = p
    result["base"] = base_info
    L.append("")
    L.append("Verdicts (card E4 stage 2b pass/fail rules):")
    for k, val in v.items():
        L.append(f"  {k}: " + json.dumps(val, default=float))
    L.append("Prediction checks:")
    for k, val in p.items():
        L.append(f"  {k}: {val}")
    L.append("")
    L.append("EXPLORATORY (added 9 Dec ~3:20 am ET after reading 2-3 seeds; not a card prediction): share of questions")
    L.append("with a wrong / right majority answer on which all 8 samples at T=1.0 agree. Base = stage-1 5 sampling seeds.")
    for task, b in base_info.items():
        uw, ur = b["unanimous_wrong_stage1"], b["unanimous_right_stage1"]
        L.append(f"  {task:5} base     unanimous-on-wrong {f1(nanmean(uw), True):>5}% (seeds {f1(min(uw), True)}-"
                 f"{f1(max(uw), True)})  unanimous-on-right {f1(nanmean(ur), True):>5}%")
        for reward in REWARDS:
            cl = result["cells"].get(f"{task}/{reward}")
            if not cl or not cl["n_post"]:
                continue
            uw = [x for x in cl["post_unanimous_wrong"] if not np.isnan(x)]
            ur = [x for x in cl["post_unanimous_right"] if not np.isnan(x)]
            nw = [int(x) for x in cl["post_n_wrong"] if not np.isnan(x)]
            L.append(f"  {task:5} {reward:8} unanimous-on-wrong {f1(nanmean(uw), True):>5}% (per seed "
                     f"{' '.join(f1(x, True) for x in uw)}; wrong n {' '.join(map(str, nw))})  unanimous-on-right "
                     f"{f1(nanmean(ur), True):>5}%  (post n={len(uw)})")
    text = "\n".join(L) + "\n"
    print(text)
    (root / "arc_rl_report.txt").write_text(text)
    (root / "arc_rl_report.json").write_text(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
