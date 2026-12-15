"""Check printed numbers against the review, validate the PDF and pack its LaTeX sources."""
import csv
import json
from pathlib import Path
import re
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED
import fitz

here = Path(__file__).resolve().parent
review = here.parent / "results"
root = here.parents[2]
tex = (here / "paper.tex").read_text()
build = here / "build"
build.mkdir(exist_ok=True)
data = json.loads((here / "figure_data.json").read_text())
checks = []


def row(name, **where):
    with (review / (name + ".csv")).open() as f:
        result, = [r for r in csv.DictReader(f) if all(r[k] == v for k, v in where.items())]
    return result


def number(value, digits=1, factor=100):
    return f"{factor * float(value):.{digits}f}"


def ci(r, method="cross", digits=1, factor=100):
    values = [number(r[method + suffix], digits, factor) for suffix in ("_low", "_high")]
    return "[" + ",".join(values) + "]"


def includes(s, origin):
    assert s in re.sub(" +", " ", tex), (origin, s)
    checks.append((origin, s))


def table(stub, values, origin):
    includes(stub + " & " + " & ".join(values) + r"\\", origin)


stage = json.loads((root / "runs/arc_formats_v1_ginkgo/e4_report.json").read_text())
for size in ("0.5B", "1.5B", "3B"):
    cells = stage[f"Qwen2.5-{size}-Instruct"]["cells"]
    aurocs = [mean(cells[t]["auroc_per_seed"]) for t in ("arc4", "arc2", "arcyn")]
    values = [f"{v:.3f}" for v in aurocs] + [f"${aurocs[2]-aurocs[0]:+.3f}$"]
    table(size, values, "e4_report.json")
for task, title in [("arcyn", "Verification"), ("arc2", "Two choices")]:
    def greedy(left, reader="strict", evaluator="train_eval"):
        return row("greedy", task=task, reader=reader, evaluator=evaluator,
                   left=left, right="vote", questions="294")
    b, g = greedy("base"), greedy("gold")
    assert b["n"] == g["n"] == b["positive"] == g["positive"] == "5"
    assert g["mean"] == greedy("gold", "loose")["mean"]
    accuracy = [number(r["left_acc"]) for r in (b, g)] + [number(g["right_acc"])]
    gaps = ["$" + number(r["mean"]) + r"\ " + ci(r) + "$" for r in (b, g)]
    table(title, accuracy + gaps, "greedy.csv")
    includes(number(b["t_low"]) + " to " + number(b["t_high"]), "greedy.csv")
    includes(number(greedy("base", "loose")["mean"]), "greedy.csv")
    if task == "arcyn":
        includes(ci(greedy("gold", "single_box"), "t"), "greedy.csv")
    else:
        includes(number(greedy("gold", evaluator="sweep_post")["mean"]) + " points", "greedy.csv")

for policy in ["base", "vote", "gold"]:
    keys = ("coverage", "event", "error_if_unanimous", "unanimous_if_error")
    vals = [number(row("error_rates", task="arc2", arm=policy, metric=k)["mean"]) for k in keys]
    table(policy.title(), vals, "error_rates.csv")
for reader in ("strict", "loose"):
    r = row("scale", reader=reader, population="all")
    includes(ci(r, "cross", 3, 1), "scale.csv")
    includes(number(r["mean"], 3, 1), "scale.csv")
for right, metric, digits, factor in (("gold", "wrong_unanimous", 1, 100), ("base", "auc", 3, 1)):
    r = row("unanimity", task="arc2", left="vote", right=right, metric=metric)
    includes(number(r["mean"], digits, factor), "unanimity.csv")
    includes(ci(r, "cross", digits, factor), "unanimity.csv")
for left in ("gold", "mix4"):
    r = row("contrasts", task="arc4", split="eval", left=left, right="vote")
    includes(ci(r, "t"), "contrasts.csv")
    includes(number(r["mean"]), "contrasts.csv")
    if left == "gold":
        includes(ci(r, "q"), "contrasts.csv")
for term in ("unreadable", "readable"):
    r = row("partition", task="arc2", evaluator="train_eval", reader="strict", term=term)
    includes(number(r["mean"], 2), "partition.csv")
    if term == "readable":
        includes(ci(r, "cross", 2), "partition.csv")
for k in ("Train agreement", "signal", "Dev accuracy"):
    vals = data["verification"]["vote"][k]
    for v in (vals[0], vals[-1]):
        includes(number(v, 1, 100 if k == "signal" else 1) + r"\%", "figure_data.json")
counts = data["initially_correct"]["vote"]["wrong_by_seed"]
includes(", ".join(map(str, counts[:-1])) + " and " + str(counts[-1]), "figure_data.json")
assert data["initially_correct"]["gold"]["wrong_by_seed"] == [0, 1, 0, 0, 0]
assert data["initially_correct"]["correct_A"] == 18
# Check the opening example against every available Vote run, including counterexamples.
example = data["initially_correct"]
assert example["base_example"] == ["A"] * 8
assert example["vote"]["wind"].count(["B"] * 8) == 3
assert example["vote"]["wind"].count(["A"] * 8) == 2
includes("hail on all eight attempts in three of five runs", "figure_data.json")
includes("In the other two runs it still chose wind every time", "figure_data.json")
for seed in [0, 2, 4]:
    samples = root / "runs/arc_formats_rl_v1_ginkgo" / f"arc2-vote-s{seed}/post/t1_s0.per_question.json"
    stored = {r["qid"]: r["keys"] for r in json.loads(samples.read_text())}
    assert all(stored[q] == ["B"] * 8 for q in example["order"])
includes("every sample on these 25 questions was B", "post/t1_s0.per_question.json")
for seed in ["0", "1"]:
    r = row("health", task="arcyn", arm="random", seed=seed)
    includes(number(r["share"]) + r"\%", "health.csv")
    if seed == "1":
        includes(number(1-float(r["readable"])) + r"\%", "health.csv")
followup = here.parent / "followup"
combined = json.loads((followup / "summary.json").read_text())["verification"]["comparisons"]["retained"]["combined"]
assert combined["seeds"] == [0, 1, 2, 3, 4] and combined["format_minus_vote_accuracy"]["positive"] == 5
for key in ("format_minus_vote_accuracy", "vote_minus_format_share"):
    r = combined[key]
    includes(number(r["mean"]) + " points", "followup/summary.json")
    includes("$[" + number(r["t_low"]) + "," + number(r["t_high"]) + "]$", "followup/summary.json")
with (followup / "controls.csv").open() as f:
    fmt = [r for r in csv.DictReader(f) if r["cohort"] == "retained"]
assert len(fmt) == 5
assert sum(float(r["vote_share"]) == 1 for r in fmt) == 4
# The abstract describes patterns across runs. Check them against each original
# evaluation, keeping the numerical comparisons in the tables and results text.
with (review / "health.csv").open() as f:
    runs = [r for r in csv.DictReader(f) if r["path"].startswith("runs/arc_formats_rl_v1_ginkgo/")]
for task, expected in (("arcyn", 5), ("arc2", 4), ("arc4", 2)):
    for arm in ("vote", "gold"):
        group = [r for r in runs if r["task"] == task and r["arm"] == arm]
        assert sorted(int(r["seed"]) for r in group) == list(range(5))
        assert sum(float(r["share"]) >= .90 for r in group) == (expected if arm == "vote" else 0)
        if arm == "vote":
            constant = sorted(r["top"] for r in group if float(r["share"]) == 1)
            if task == "arcyn":
                assert constant == ["no", "no", "no", "yes"]
            if task == "arc4":
                assert constant == ["B", "D"]
includes("one run always answered yes and three always answered no", "health.csv")
includes("Four two-choice and two four-choice runs also collapsed", "health.csv")
includes(r"None of the 15 \textsc{Gold} runs reached the cutoff", "health.csv")
includes("in all five pairs, by " + number(combined["format_minus_vote_accuracy"]["mean"]) + " points", "followup/summary.json")
includes(number(mean(float(r["format_accuracy"]) for r in fmt)) + r"\% accuracy", "followup/controls.csv")
includes(number(max(float(r["format_share"]) for r in fmt)) + r"\% of questions", "followup/controls.csv")
includes(number(row("greedy", task="arcyn", reader="strict", evaluator="train_eval", left="base", right="vote",
                    questions="294")["left_acc"]) + r"\% for \textsc{Base}", "greedy.csv")
pdf = fitz.open(here / "paper.pdf")
assert len(pdf) == 8
assert (here / "paper.pdf").read_bytes() == (build / "paper.pdf").read_bytes()
assert not re.search("Overfull|undefined|Missing character|LaTeX Warning", (build / "paper.log").read_text())
assert "Warning" not in (build / "paper.blg").read_text()
for i, page in enumerate(pdf):
    assert page.rect.width == 612 and page.rect.height == 792
    body = page.get_text()
    assert "Course project" in body and "??" not in body and "Published as" not in body
    assert body.strip().endswith(str(i+1))
    assert all(b[0] >= 107 and b[2] <= 505 for b in page.get_text("blocks"))
    for font in page.get_fonts():
        assert pdf.extract_font(font[0])[3]
    page.get_pixmap(matrix=fitz.Matrix(1.05, 1.05)).save(build / f"p{i+1}.png")
assert "REFERENCES" in pdf[-1].get_text()
assert {l["uri"] for l in pdf[-1].get_links() if "uri" in l} == set(
    re.findall(r"https://arxiv.org/abs/[\d.]+", (here / "references.bib").read_text()))
report = dict(pages=len(pdf), numeric_checks=checks, tables=tex.count(r"\begin{table}"),
              figures=tex.count(r"\begin{figure}"), citations=len(pdf[-1].get_links()))
(build / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
parts = ["paper.tex", "references.bib", "iclr2027_conference.sty", "iclr2027_conference.bst",
         "figures/paired.pdf", "figures/training.pdf", "figures/reversals.pdf"]
with ZipFile(here / "paper-source.zip", "w", compression=ZIP_DEFLATED) as z:
    for name in parts:
        z.write(here / name, name)
print(f"Passed {len(checks)} source checks and PDF checks. Wrote paper-source.zip.")
