"""A transparent line edit of paper.tex. Flags suggest where to read, never who wrote it."""
from pathlib import Path
import json
import re
from collections import Counter
from statistics import median

here = Path(__file__).resolve().parent
source = (here / "paper.tex").read_text()
out = here / "build"
out.mkdir(exist_ok=True)
stock = [
    "in today's", "it is important to note", "it is worth noting", "delve", "multifaceted",
    "sheds light on", "underscores", "robust framework", "paves the way", "compelling",
    "leverage", "paradigm shift", "novel", "clearly demonstrates", "proves", "guarantees",
    "state of the art", "groundbreaking", "in conclusion", "a simple pattern",
]
terms = {
    "ARC": "AI2 Reasoning Challenge", "AUROC": "area under the receiver operating characteristic curve",
    "GRPO": "group relative policy optimization", "KL": "Kullback--Leibler",
}
abbr = {}
sentences = []
display = False
section = "Abstract"
for n, line in enumerate(source.splitlines(), start=1):
    line = line.strip()
    if line.startswith(r"\section*") or line.startswith(r"\bibliography"):
        break
    if line == r"\begin{abstract}":
        display = True
    if line.startswith(r"\section{"):
        section = line[9:-1]
    if not display or not line or line.startswith(("%", "\\")) and not line.startswith(
        (r"\caption{", r"\textsc{", r"\emph{")):
        continue
    if "&" in line or line.startswith(("r_i", "C(q)")):
        continue
    for token, definition in terms.items():
        if token not in abbr and re.search(r"\b"+token+r"\b", line):
            abbr[token] = {"line": n, "section": section, "expanded_here": definition.lower() in line.lower()}
    line = re.sub(r"\\cite[pt]\{.*?\}", "", line)
    line = re.sub(r"\\ref\{.*?\}", "X", line)
    line = re.sub(r"\$[^$]*\$", "expression", line)
    line = re.sub(r"\\[a-zA-Z]+\{([^{}]*)\}", r"\1", line).replace(r"\%", "%")
    line = re.sub(r"[{}]", "", line).replace("~", " ").replace("--", " ")
    line = re.sub(r" +([,.])", r"\1", line)
    for sentence in re.split(r"(?<=[.?!])\s+(?=[A-Z])", line.strip()):
        words = re.findall(r"[A-Za-z0-9]+(?:[-.',][A-Za-z0-9]+)*", sentence)
        if words:
            sentences.append((n, section, sentence, len(words)))
lengths = [s[3] for s in sentences]
flags = [{"line": n, "words": count, "sentence": s}
         for n, _, s, count in sentences if count > 27]
report = {
    "sentences": len(sentences), "median_words": median(lengths), "max_words": max(lengths),
    "over_27": flags, "terms": abbr,
    "phrases": [{"line": n, "term": t} for n, _, s, _ in sentences for t in stock
                if re.search(r"\b" + re.escape(t) + r"\b", s.lower())],
    "starts": Counter(" ".join(s.lower().split()[:3]) for _, _, s, _ in sentences).most_common(5),
}
(out / "prose.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
