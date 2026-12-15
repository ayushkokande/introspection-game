"""Re-score saved texts and compute AUROC by concordant pairs on the discrete count scale."""

from collections import defaultdict

from evidence import (
    E3,
    MODEL,
    NBOOT,
    RD,
    RL,
    RNG,
    S1,
    Counter,
    D,
    R,
    dump,
    index,
    lines,
    load,
    np,
    sha,
    stats,
    table,
)
from loose_reader import read_key_loose

from introspect.tasks import gold_keys, read_key


def auc(k, y, ix=None):
    """P(positive count > negative) plus half ties, vectorized for paired resampling."""
    if ix is None:
        ix = np.arange(len(k))[None, :]
    g = np.arange(len(ix))[:, None] * 18 + (k + 9 * y)[ix]
    hist = np.bincount(g.ravel(), minlength=18 * len(ix)).reshape(len(ix), 18)
    neg, pos = hist[:, :9], hist[:, 9:]
    den = pos.sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore"):
        return ((neg.cumsum(1) - neg / 2) * pos).sum(1) / den


def check(raw, items, source, temp, seed, loose=False):
    folder = raw.parent
    meta = load(raw.with_suffix(".meta.json"))
    assert meta["seed"] == seed and meta["n_items"] == len(items)
    assert meta["decoding"]["n"] == 8 and meta["decoding"]["do_sample"]
    greedy = index(lines(folder / "greedy.jsonl"))
    assert greedy.keys() == items.keys()
    groups = defaultdict(list)
    for r in lines(raw):
        groups[r["qid"]].append(r)
    assert groups.keys() == items.keys()
    if source == "local":
        saved = lines(folder / "per_question.jsonl")
        s = load(folder / "summary.json")
    else:
        prefix = folder / raw.stem
        if loose:
            prefix = R / "agreement_sweep_v1_loose" / raw.parts[-3] / folder.name / (raw.stem + ".loose")
        saved = load(str(prefix) + ".per_question.json")
        s = load(str(prefix) + ".summary.json")
    assert list(index(saved)) == list(items)
    reader = read_key_loose if loose else read_key
    counts, y = [], []
    for r in saved:
        q = r["qid"]
        item = items[q]
        gs = gold_keys(item)
        task = item["task"]
        records = groups[q]
        assert sorted(z["sample"] for z in records) == list(range(8))
        keys = [reader(z["text"], task) for z in records]
        assert keys == r["keys"]
        c = Counter(k for k in keys if k is not None)
        n = max(c.values(), default=0)
        choices = sorted(k for k in c if c[k] == n)
        digest = int(sha256_id(q), 16)
        rng = np.random.default_rng([seed, digest])
        pred = choices[rng.integers(len(choices))] if choices else None
        assert pred == r["majority_key"] and (pred in gs) == r["majority_correct"]
        assert n / 8 == r["agreement"] and (len(choices) > 1) == r["tie"]
        assert (
            r["readable"] == sum(c.values()) / 8 and r["sample_accuracy"] == sum(k in gs for k in keys) / 8
        )
        assert r["majority_expected"] == sum(k in gs for k in choices) / max(1, len(choices))
        assert r["greedy_correct"] == (reader(greedy[q]["text"], task) in gs)
        counts.append(n)
        y.append(int(pred in gs))
    for k in (
        "greedy_correct",
        "agreement",
        "readable",
        "sample_accuracy",
        "majority_expected",
        "majority_correct",
    ):
        assert np.isclose(np.mean([r[k] for r in saved]), s[k])
    x, y = np.array(counts), np.array(y)
    a = auc(x, y)[0]
    assert np.isclose(a, s["auroc"] if s["auroc"] is not None else np.nan, equal_nan=True)
    boot = auc(x, y, np.random.default_rng(RNG).integers(len(x), size=(NBOOT, len(x))))
    ci = np.nanpercentile(boot, [2.5, 97.5])
    assert np.allclose(ci, [np.nan if z is None else z for z in s["auroc_ci"]], equal_nan=True)
    sat = x == 8
    row = dict(
        source=source,
        raw=str(raw),
        task=task,
        temp=temp,
        seed=seed,
        reader="loose" if loose else "strict",
        n=len(x),
        wrong=sum(y == 0),
        greedy=s["greedy_correct"],
        readable=s["readable"],
        agreement=x.mean() / 8,
        majority=y.mean(),
        auc=a,
        low=ci[0],
        high=ci[1],
        valid_boot=np.isfinite(boot).sum(),
        saturated=sat.mean(),
        unanimous_wrong=sat[y == 0].mean() if (y == 0).any() else np.nan,
        brier_share=((x / 8 - y) ** 2).mean(),
        invalid_letter=sum(k not in (None, "A", "B") for r in saved for k in r["keys"])
        if task == "arc2"
        else 0,
    )
    rows.append(row)
    return x, y


def sha256_id(q):
    import hashlib

    return hashlib.sha256(q.encode()).hexdigest()[:8]


rows, gaps, summary = [], [], {}
by_seed = {}
loose_prov = load(R / "agreement_sweep_v1_loose/provenance.json")
assert sha("scripts/loose_reader.py") == loose_prov["loose_reader_sha256"]
assert sha(E3 / "plan.json") == loose_prov["source_plan_sha256"]
for path in sorted((R / "local_baseline_v1").glob("*/sampled.jsonl")):
    check(path, index(lines(path.parent / "questions.jsonl")), "local", 1, 0)
for path in sorted((R / "reader_dev_v1").glob("*/*/questions.jsonl")):
    ids = set(index(lines(path)))
    task = path.parent.name
    assert ids <= set(index(lines(RD / f"{task}_train.jsonl")))
    assert not ids & set(index(lines(RD / f"{task}_eval.jsonl")))
    assert Counter(r["qid"] for r in lines(path.parent / "t1.0.jsonl")) == {q: 8 for q in ids}
    assert set(index(lines(path.parent / "greedy.jsonl"))) == ids
    summary["reader_dev_cells"] = summary.get("reader_dev_cells", 0) + 1
for root, source, data in ((E3, "E3", RD), (S1, "E4", D)):
    plan = load(root / "plan.json")
    cfg = plan["config"]
    for model in cfg["models"]:
        name = model.split("/")[-1]
        for task in cfg["tasks"]:
            ev = index(lines(data / f"{task}_eval.jsonl"))
            items = {q: ev[q] for q in plan["qids"][task]}
            for temp in cfg["temperatures"]:
                for seed in cfg["sampling_seeds"]:
                    tag = f"t{temp:.1f}" + (f"_s{seed}" if source == "E4" else "")
                    folder = root / name / task
                    settings = load(folder / (tag + ".settings.json"))
                    assert settings["temperature"] == temp and settings["samples"] == 8
                    assert settings["max_new_tokens"] == cfg["max_new_tokens"][task]
                    assert settings["revision"] == load(root / "revisions" / (name + ".json"))["revision"]
                    raw = folder / (tag + ".jsonl")
                    x, y = check(raw, items, source, temp, seed)
                    if source == "E3":
                        check(raw, items, source, temp, seed, True)
                    else:
                        assert list(items) == list(ev)
                        ix = np.argsort([r["source_qid"] for r in items.values()])
                        by_seed[name, task, seed] = x[ix], y[ix]
        if source == "E4":
            old = load(root / "e4_report.json")[name]
            for task, key in (("arcyn", "primary_arcyn_minus_arc4"), ("arc2", "secondary_arc2_minus_arc4")):
                boot = np.random.default_rng(RNG).integers(len(ix), size=(NBOOT, len(ix)))

                def gap(i=None):
                    return np.array(
                        [
                            auc(*by_seed[name, task, z], i) - auc(*by_seed[name, "arc4", z], i)
                            for z in cfg["sampling_seeds"]
                        ]
                    )

                v = gap().ravel()
                ci = np.percentile(gap(boot).mean(0), [2.5, 97.5])
                assert np.allclose(v, old[key]["per_seed"]) and np.allclose(ci, old[key]["ci"])
                gaps.append(dict(model=name, task_minus_arc4=task, **stats(v), q_low=ci[0], q_high=ci[1]))
report = load(RL / "arc_rl_report.json")
for raw in sorted(RL.glob("*/post/t1_s0.jsonl")):
    d = raw.parent.parent
    ident = load(raw.parent / "identity.json")
    task = ident["task"]
    assert sha(D / f"{task}_eval.jsonl") == ident["data_sha256"]
    assert ident["adapter_sha256"] == load(raw.parent / "t1_s0.summary.json")["adapter_sha256"]
    for name, orig in (("greedy", "greedy"), ("t1_s0", "t1.0_s0")):
        a = load(raw.parent / (name + ".meta.json"))
        b = load(S1 / MODEL / task / (orig + ".meta.json"))
        assert all(a[k] == b[k] for k in ("prompt_sha256", "decoding", "batch_prompts", "seed"))
    check(raw, index(lines(D / f"{task}_eval.jsonl")), "post", 1, 0)
    if d.name.startswith("base"):
        summary["base_arc4_sample_bytes_identical"] = sha(raw) == sha(S1 / MODEL / task / "t1.0_s0.jsonl")
    else:
        _, arm, seed = d.name.split("-")
        c = report["cells"][task + "/" + arm]
        j = c["seeds"].index(int(seed[1:]))
        for field, col in (
            ("auc", "post_auroc_all"),
            ("saturated", "post_saturated"),
            ("unanimous_wrong", "post_unanimous_wrong"),
        ):
            assert np.isclose(rows[-1][field], c[col][j])
table("sampling.csv", rows)
table("format_gaps.csv", gaps)
summary["complete_scoring_passes"] = len(rows)
summary["nonfinite_auc_paths"] = [r["raw"] for r in rows if not np.isfinite(r["auc"])]
dump("sampling_checks.json", summary)
