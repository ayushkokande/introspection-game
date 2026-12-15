"""Match the paper's tables and headline contrasts to the project files. CPU only."""
from pathlib import Path
from statistics import mean
from hashlib import sha256
import csv
import json

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
ROOT = HERE.parents[2]
RESULTS = REVIEW / "results"
tex = (HERE / "study.tex").read_text()
checks = []


def data(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def find(name, **selectors):
    matches = [r for r in table(RESULTS / (name + ".csv"))
               if all(r[key] == value for key, value in selectors.items())]
    assert len(matches) == 1, (name, selectors)
    return matches[0]


def printed(path, *values):
    for value in values:
        assert value in tex, (path, value)
    checks.append({"source": str(path.relative_to(ROOT)), "matched": list(values)})


def pct(x, places=1):
    return f"{100 * float(x):.{places}f}"


def ci(row, kind="cross", decimal=False):
    fmt = (lambda x: f"{float(x):.3f}") if decimal else pct
    return "[" + ",".join(fmt(row[kind + key]) for key in ("_low", "_high")) + "]"


def tabrow(name, entries):
    return " & ".join([name] + entries)


def check_data():
    old = (REVIEW / "paper/paper.tex").read_bytes()
    new = (HERE / "main.tex").read_bytes()
    marker = b"\\end{abstract}"
    assert new.count(marker) == old.count(marker) == 1
    assert new.split(marker)[0] == old.split(marker)[0]
    for fig in ("reversals", "paired", "training"):
        p = Path("figures") / (fig + ".pdf")
        assert (HERE/p).read_bytes() == (REVIEW/"paper"/p).read_bytes()

    sweep = table(RESULTS / "sampling.csv")
    for reader, title in (("strict", "Boxed"), ("loose", "Allow unboxed")):
        cells = {r["task"]:r for r in sweep if r["reader"] == reader and r["temp"] == "1.0"
                 and r["source"] == "E3" and "1.5B" in r["raw"] and r["seed"] == "0"}
        assert len(cells) == 4 and all(r["n"] == "100" for r in cells.values())
        printed(RESULTS / "sampling.csv", tabrow(title, [f"{float(cells[t]['auc']):.3f}"
                for t in ("gsm8k", "trivia", "arc", "yesno")]))
    counts = data(RESULTS / "validation.json")
    assert counts["arc2_eval"] == {"A":147, "B":148}
    assert counts["arcyn_eval"] == {"yes":147, "no":148}
    assert sum(counts["arcyn_train"].values()) == 1116
    assert all(not data(RESULTS / "exposure.json")[task]["train_exposure"] for task in ("arc4","arc2","arcyn"))
    printed(RESULTS / "validation.json", "147 items and B on 148", "1,116 training questions")
    scores = ROOT / "runs/arc_formats_v1_ginkgo/e4_report.json"
    cells = data(scores)["Qwen2.5-1.5B-Instruct"]["cells"]
    printed(scores, *(f"{mean(cells[t]['auroc_per_seed']):.3f}" for t in ("arcyn","arc2","arc4")))
    gap = find("format_gaps", model="Qwen2.5-1.5B-Instruct", task_minus_arc4="arcyn")
    printed(RESULTS / "format_gaps.csv", f"{float(gap['mean']):.3f}", ci(gap,"q",True))
    for reader in ("strict", "loose"):
        row = find("scale", population="all", reader=reader)
        printed(RESULTS / "scale.csv", f"{float(row['mean']):.3f}", ci(row,decimal=True))

    def comparison(task, left, right="vote", reader="strict"):
        return find("greedy", task=task, evaluator="train_eval", questions="294",
                    left=left, right=right, reader=reader)

    for task, title, collapsed in (("arcyn", "Verification",5), ("arc2", "Two choices",4),
                                    ("arc4", "Four choices",2)):
        b, g = (comparison(task, which) for which in ("base", "gold"))
        assert b["n"] == g["n"] == "5"
        assert b["right_acc"] == g["right_acc"]
        if task != "arc4":
            assert b["positive"] == g["positive"] == "5"
        printed(RESULTS / "greedy.csv", tabrow(title, [pct(b["left_acc"]), pct(g["left_acc"]),
                pct(g["right_acc"])] + ["$"+pct(r["mean"])+r"\ "+ci(r)+"$" for r in (b,g)]),
                ci(b,"t"))
        assert int(find("arms", task=task, arm="vote")["top90"]) == collapsed
        assert int(find("arms", task=task, arm="gold")["top90"]) == 0
    for name in ("readable", "unreadable"):
        r = find("partition", task="arc2", evaluator="train_eval", reader="strict", term=name)
        printed(RESULTS / "partition.csv", pct(r["mean"],2))
        if name == "readable":
            printed(RESULTS / "partition.csv", "[" + pct(r["cross_low"],2)+","+pct(r["cross_high"],2)+"]")
    printed(RESULTS / "greedy.csv", pct(comparison("arc2","gold","base")["mean"],2))
    box = comparison("arcyn","gold",reader="single_box")
    printed(RESULTS / "greedy.csv", pct(box["mean"]), ci(box,"t"))
    assert any(x["path"].endswith("arcyn-gold-s4") and x["multiple"]=="109"
               and x["conflicting_readable_keys"]=="0" for x in table(RESULTS/"boxes.csv"))
    mix = find("contrasts", task="arc4", left="mix4", right="vote", split="eval")
    printed(RESULTS / "contrasts.csv", pct(mix["mean"]), ci(mix,"t"))
    assert find("arms",task="arc4",arm="mix4")["top90"] == "3"

    source = REVIEW / "followup/summary.json"
    follow = data(source)
    combined = follow["verification"]["comparisons"]["retained"]["combined"]
    for name in ("format_minus_vote_accuracy","vote_minus_format_share"):
        r = combined[name]
        printed(source, pct(r["mean"]), ci(r, "t"))
    for task in ("arcyn","arc2"):
        r = follow["retention"]["base_minus_trained"][task+"_strict_vote"]
        printed(source, pct(r["mean"]), str(r["questions"]))
    lost = [r for r in table(REVIEW / "followup/transitions.csv")
            if r["reader"]=="strict" and r["arm"]=="vote"]
    assert len(lost) == 10 and all(r["lost_to_unreadable"]=="0" for r in lost)
    assert any(r["lost"]=="108" and r["corrected"]=="18" and r["seed"]=="0" for r in lost)

    count = data(HERE / "group_counts.json")
    a,b = count["vote"]["pooled"][::3]
    assert a["groups"] == b["groups"] == 640
    printed(HERE / "group_counts.json", f"{a['unanimous_wrong']} groups were unanimously wrong",
            f"{b['unanimous_wrong']} were unanimously wrong and {b['unanimous_correct']} unanimously right",
            f"All {b['unanimous_correct'] + b['unanimous_wrong']} of these groups",
            f"just {count['gold']['pooled'][-1]['unanimous_wrong']} groups",
            *(pct(r["variable_reward"]/r["groups"]) for r in (a,b)),
            *(pct(r["vote_matches"]/(8*r["groups"])) for r in (a,b)))
    figures = REVIEW / "paper/figure_data.json"
    fd = data(figures)
    for k in ("Dev top answer", "Dev accuracy"):
        v = fd["verification"]["vote"][k]
        printed(figures, f"{v[0]:.1f}", f"{v[-1]:.1f}")
    rev = fd["initially_correct"]
    assert rev["correct_A"] == 18 and len(rev["order"]) == 25
    assert rev["vote"]["wind"].count(["B"]*8) == 3 and rev["vote"]["wind"].count(["A"]*8) == 2
    assert sum(rev["gold"]["wrong_by_seed"]) == 1
    printed(figures, ", ".join(map(str,rev["vote"]["wrong_by_seed"][:-1]))+" and "+str(rev["vote"]["wrong_by_seed"][-1]))
    for arm in ("base","gold","vote"):
        values = [pct(find("error_rates",task="arc2",arm=arm,metric=m)["mean"])
                  for m in ("coverage","event","error_if_unanimous")]
        printed(RESULTS / "error_rates.csv", tabrow(arm.title(),values))
    for right, metric in (("gold","wrong_unanimous"),("base","auc")):
        r = find("unanimity",task="arc2",left="vote",right=right,metric=metric)
        printed(RESULTS / "unanimity.csv", f"{float(r['mean']):.3f}" if metric=="auc" else pct(r["mean"]),
                ci(r,decimal=metric=="auc"))

    path = ROOT / "runs/e5_certainty_v1/e5_certainty_report.json"
    for model, expected in (("7B",1),("3B",0)):
        rows = [r for r in data(path)["contrasts"] if "-"+model+"-" in r["a"] and "-1.5B-" in r["b"]]
        assert len(rows)==5 and sum(r["ci_low"]>0 for r in rows)==expected
        assert all(r["ci_high"]>0 for r in rows)
        if model=="7B":
            eligible = [r["n_questions_mixed_in_both"] for r in rows]
            printed(path,f"{min(eligible)}--{max(eligible)} questions")
    path = ROOT / "runs/e5_certainty_rl_v1/e5_training_report.json"
    for model, cell in data(path)["sizes"].items():
        runs = cell["runs"]
        assert len(runs)==5 and all(r["evaluation"]["accuracy"] < cell["base"]["accuracy"] for r in runs)
        assert sum(r["dev"]["readable"]==0 for r in runs)==(3 if model=="1.5B" else 0)
        assert sum(r["dev"]["top_share"]>=.90 for r in runs)==(2 if model=="1.5B" else 0)
        delta = cell["accuracy_change_t95"]
        printed(path, tabrow(model, [str(cell["collapsed"])+"/5",pct(cell["base"]["accuracy"])+r"\%",
                    "$"+pct(delta["mean"])+r"\ ["+pct(delta["low"])+","+pct(delta["high"])+"]$"]))
    path = REVIEW / "e6/validation.json"
    v = data(path)
    assert [v["judges"][j]["correct"] for j in ("llm","nli","bertscore")] == [44,41,37]
    assert v["judges"]["llm"]["missed_match"] == 6 and v["judges"]["llm"]["false_merge"]==0
    assert v["unique_label_questions"]["shared"]==18
    assert [k for k,x in v["verdict"].items() if x["usable"]] == ["llm"]
    verdict = v["verdict"]["llm"]
    printed(path, f"{verdict['intervals_include_zero']} of {verdict['intervals']}", "matching 44 labels",
            "41 for bidirectional entailment and 37 for BERTScore")
    path = REVIEW / "e6/by_model.csv"
    llm = [r for r in table(path) if r["judge"]=="llm"]
    assert len(llm)==4 and all(float(r["judge_share"]) > float(r["exact_share"]) for r in llm)
    row, = [r for r in llm if "-3B-" in r["model"]]
    printed(path,pct(row["exact_share"]),pct(row["judge_share"]),
            f"{float(row['exact_auroc']):.3f}",f"{float(row['judge_auroc']):.3f}")
    path = REVIEW / "checkpoint_submission/verification.json"
    adapters = data(path)
    assert adapters["adapters"]==adapters["forward_checks"]==55
    printed(path, f"All {adapters['adapters']} final LoRA adapters")
    report = {"abstract_matches_saved_source":True, "abstract_sha256":sha256(
              new.split(b"\\begin{abstract}")[1].split(marker)[0]).hexdigest(), "checks":checks}
    (HERE / "result_checks.json").write_text(json.dumps(report, indent=2)+"\n")
    print("Matched printed results and checked abstract.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    check_data()
