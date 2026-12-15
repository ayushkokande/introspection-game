"""Cross-check the CPU follow-up against the original saved greedy records and run table."""
import csv
import json
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
review_results = here.parent / "results"
runs = here.parents[2] / "runs/arc_formats_rl_v1_ginkgo"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def original(path):
    data = [json.loads(s) for s in path.read_text().split("\n") if s.strip()]
    out = {d["qid"]: d for d in data}
    assert len(data) == len(out)
    return out


def close(x, y):
    assert abs(float(x) - float(y)) < 1e-12, (x, y)


def main():
    summary = json.loads((here / "summary.json").read_text())
    skips = json.loads((review_results / "exposure.json").read_text())
    transitions = rows(here / "transitions.csv")
    groups = summary["retention"]["base_minus_trained"]
    for task in ("arcyn", "arc2"):
        base = original(runs / f"base-{task}/eval_base.jsonl")
        eligible = {q for q, r in base.items() if r["key"] is not None} - set(skips[task]["eval_ids"])
        for arm in ("vote", "gold"):
            for reader in ("strict", "loose"):
                subset = [r for r in transitions if (r["task"], r["arm"], r["reader"]) ==
                          (task, arm, reader)]
                assert [int(r["seed"]) for r in subset] == list(range(5))
                losses = []
                for r in subset:
                    if reader == "strict":
                        saved = original(runs / f"{task}-{arm}-s{r['seed']}/eval_final.jsonl")
                        lost = {q for q in eligible if base[q]["correct"] and not saved[q]["correct"]}
                        fixed = {q for q in eligible if not base[q]["correct"] and saved[q]["correct"]}
                        assert int(r["lost"]) == len(lost) and int(r["corrected"]) == len(fixed)
                        assert int(r["lost_to_unreadable"]) == sum(saved[q]["key"] is None for q in lost)
                        assert len(eligible) == int(r["n_base_readable"])
                    assert int(r["base_right"]) - int(r["trained_right"]) == int(r["lost"]) - int(r["corrected"])
                    losses.append((int(r["lost"]) - int(r["corrected"])) / int(r["n_base_readable"]))
                close(mean(losses), groups[f"{task}_{reader}_{arm}"]["mean"])
    health = {r["path"]: r for r in rows(review_results / "health.csv")}
    for r in rows(here / "controls.csv"):
        if r["cohort"] == "original" and int(r["seed"]) < 2:
            for arm in ("vote", "format"):
                h = health[f"runs/arc_formats_rl_v1_ginkgo/arcyn-{arm}-s{r['seed']}"]
                for key in ("share", "accuracy"):
                    close(r[f"{arm}_{key}"], h[key])
    manifest = json.loads((here / "control_plan.json").read_text())
    args = json.loads((runs / "arcyn-format-s0/args.json").read_text())
    assert [conf["seed"] for conf in manifest["parsed_training_configs"]] == [2, 3, 4]
    for conf in manifest["parsed_training_configs"]:
        assert {k for k in conf if conf[k] != args[k]} == {"out", "seed"}
    print("Strict transitions, loss accounting, original control scores and configuration diffs match.")


if __name__ == "__main__":
    main()
