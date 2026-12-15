"""Recheck E6 against the saved baselines and summarize the pre-specified decision rule."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import judge_agreement as ja
from introspect.tasks import gold_keys


def load(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s]


def write_table(filename, rows):
    with (HERE / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)


def auc(draws, score, y, k):
    """Compute AUC by counting positive-negative wins, including half credit for ties."""
    # The only possible scores are multiples of 1/k.
    strength = np.rint(k * score).astype(int)
    check(strength / k, score)
    bins = k + 1
    offsets = np.arange(len(draws))[:, None] * bins
    idx = (strength[draws] + offsets).ravel()
    pos = np.bincount(idx, weights=y[draws].ravel(), minlength=bins*len(draws)).reshape(-1, bins)
    neg = np.bincount(idx, minlength=bins*len(draws)).reshape(-1, bins) - pos
    pairs = pos.sum(axis=1) * neg.sum(axis=1)
    wins = (pos * (np.cumsum(neg, axis=1) - neg / 2)).sum(axis=1)
    return np.divide(wins, pairs, out=np.full_like(wins, np.nan), where=pairs > 0)


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable checks.")
    cfg = load(ROOT / "configs/e6_trivia_sweep.json")
    sweep = ROOT / "runs/e6_trivia_v1"
    report = load(HERE / "e6_report.json")
    tab = {(r["model"], r["pass"], r["judge"]):r for r in report["agreement_auroc"]}
    cache = lines(HERE / "pairs.jsonl")
    pairs = {p["key"]:p for p in cache}
    by_id = {hashlib.sha256(k.encode()).hexdigest()[:24]:v for k,v in pairs.items()}
    assert len(by_id) == len(pairs) == len(cache)
    with (HERE / "annotations.csv").open(newline="") as f:
        labels = list(csv.DictReader(f))
    with (HERE / "labels.csv").open(newline="") as f:
        joined = list(csv.DictReader(f))
    assert {r["pair_id"]:(r["split"],r["label_same_1_or_0"]) for r in labels} == {
        r["pair_id"]:(r["split"],r["label_same_1_or_0"]) for r in joined}
    assert len(labels) == len(joined) == len({r["pair_id"] for r in labels}) == 100
    qsets = {}
    judge_stats = {}
    sensitivity = {}
    for split in ("dev", "test"):
        subset = [r for r in labels if r["split"] == split]
        refs = [by_id[r["pair_id"]] for r in subset]
        qsets[split] = {p["key"].split("\x1f")[0] for p in refs}
        y = np.array([int(r["label_same_1_or_0"]) for r in subset], dtype=bool)
        b = np.array([p["bertscore_f1"] for p in refs])
        if split == "dev":
            grid = np.r_[np.unique(b), np.nextafter(b.max(), np.inf)]
            tau = grid[((b[:, None] >= grid) == y[:, None]).sum(axis=0).argmax()]
            check(tau, report["judge_check"]["tau"])
        pred = {"exact":np.zeros(len(y), bool), "llm":np.array([p["llm_p_same"]>=.5 for p in refs]),
                "nli":np.array([p["nli_same"] for p in refs], dtype=bool), "bertscore":b>=tau}
        for j, p in pred.items():
            check((y==p).mean(), report["judge_check"][split+"_"+j]["accuracy"])
            if split == "test":
                judge_stats[j] = dict(correct=int(sum(p==y)), total=len(p), accuracy=float((p==y).mean()),
                                      false_merge=int(sum(p & ~y)), missed_match=int(sum(~p & y)))
                keep = np.array([v["key"].split("\x1f")[0] not in qsets["dev"] for v in refs])
                sensitivity[j] = dict(correct=int(sum((p==y) & keep)),total=int(keep.sum()))
                if j != "exact":
                    assert report["judge_check"]["usable"][j] == ((p==y).mean() >= .85)
    n, k = cfg["questions_per_task"], cfg["samples_per_group"]
    models = cfg["models"]
    seeds = cfg["sampling_seeds"]
    assert len(tab) == len(report["agreement_auroc"]) == len(models)*len(seeds)*len(ja.JUDGES)
    assert len(models) == 4 and len(seeds) == 5
    passes, stats, checked = [], [], set()
    rng = np.random.default_rng(3)
    for m in models:
        slug = ja.slug(m)
        folder = sweep / slug / "trivia"
        for seed in seeds:
            name = f"t1.0_s{seed}"
            settings = load(folder / f"{name}.settings.json")
            assert (settings["seed"], settings["model"],settings["temperature"],settings["samples"]) == (seed,m,1.,k)
            saved = load(folder / f"{name}.summary.json")
            archived = {r["qid"]:r for r in load(folder / f"{name}.per_question.json")}
            groups = ja.load_groups(sweep, ROOT/cfg["data"], "trivia", m, name)
            assert len(groups) == len(archived) == n
            for item, keys, _ in groups:
                assert keys == archived[item["qid"]]["keys"]
            draws = np.vstack([np.arange(n),rng.integers(0,n,size=(2000,n))])
            for j in ("exact","llm","nli","bertscore"):
                outcomes = []
                for item, keys, _ in groups:
                    qid = item["qid"]
                    def same(a,b):
                        if j == "exact":
                            return False
                        p = pairs[ja.pair_key(qid,a,b)]
                        return {"llm":p["llm_p_same"]>=.5, "nli":p["nli_same"],
                                "bertscore":p["bertscore_f1"]>=tau}[j]
                    outcomes.append(ja.group_outcome(keys, gold_keys(item), same, qid, seed))
                a,y,any_correct = np.asarray(outcomes).T
                row = tab[m,name,j]
                point = auc(draws,a,y,k)
                check([point[0],y.mean(),a.mean(),auc(draws[:1],a,any_correct,k)[0]],
                      [row["auroc"],row["majority_accuracy"],row["mean_agreement"],row["auroc_any_member"]])
                checked.add((m,name,j))
                if j=="exact":
                    check([a, y], [[archived[it["qid"]][field] for it,_,_ in groups]
                                   for field in ("agreement","majority_correct")])
                    check(point[0],saved["auroc"])
                    exact,exact_a,exact_y = point,a,y
                    continue
                diff = point-exact
                check(diff[0],row["diff_vs_exact"])
                lo,hi = row["diff_ci"]
                check(np.nanpercentile(diff[1:], [2.5,97.5]),[lo,hi])
                passes.append(dict(model=m,seed=seed,judge=j,exact_auroc=exact[0],auroc=point[0],
                                   delta=diff[0],ci_low=lo,ci_high=hi,includes_zero=int(lo<=0<=hi),
                                   valid_resamples=int(np.isfinite(diff[1:]).sum()),
                                   agreement_changes=int(sum(a!=exact_a)),correctness_changes=int(sum(y!=exact_y))))
        for j in ("llm","nli","bertscore"):
            block = [r for r in passes if r["model"]==m and r["judge"]==j]
            deltas = np.array([r["delta"] for r in block])
            def avg(method,field):
                return float(np.mean([tab[m,f"t1.0_s{s}",method][field] for s in seeds]))
            stats.append(dict(model=m,judge=j,usable=report["judge_check"]["usable"][j],
                              exact_auroc=avg("exact","auroc"),judge_auroc=avg(j,"auroc"),
                              delta=avg(j,"diff_vs_exact"),ci_includes_zero=sum(r["includes_zero"] for r in block),
                              seeds=len(block),exact_share=avg("exact","mean_agreement"),
                              judge_share=avg(j,"mean_agreement"),exact_accuracy=avg("exact","majority_accuracy"),
                              judge_accuracy=avg(j,"majority_accuracy"),
                              delta_seed_sd=float(deltas.std(ddof=1)),
                              negative_seeds=int((deltas < 0).sum())))
    assert checked==set(tab)
    verdict = {}
    for j,usable in report["judge_check"]["usable"].items():
        block = [r for r in stats if r["judge"]==j]
        changes = sum(r["seeds"]-r["ci_includes_zero"]>=4 for r in block)
        no_changes = sum(r["ci_includes_zero"]>=3 for r in block)
        verdict[j] = dict(usable=usable, sizes_meeting_change_rule=changes,
                          sizes_meeting_no_change_rule=no_changes,
                          intervals_include_zero=sum(r["ci_includes_zero"] for r in block),
                          intervals=sum(r["seeds"] for r in block),
                          verdict="ineligible" if not usable else "change" if changes>=2 else
                                  "no consistent change" if no_changes>=3 else "inconclusive")
    summary = dict(judges=judge_stats,threshold=.85, verdict=verdict,
        exploratory_test_pairs_on_questions_absent_from_dev=sensitivity, unique_label_questions={
        "dev":len(qsets["dev"]), "test":len(qsets["test"]), "shared":len(qsets["dev"]&qsets["test"])},
        question_count=n, samples=k, sampling_seeds=seeds, models=len(models), checked_rows=len(checked),
        bootstrap_draws=len(draws)-1, bootstrap_seed=3, bootstrap_level=.95,
        omitted_classless_draws=sum(len(draws)-1-s["valid_resamples"] for s in passes),
        gpu_hours=0)
    write_table("by_model.csv",stats)
    write_table("by_seed.csv",passes)
    (HERE/"validation.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
