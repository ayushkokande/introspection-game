"""Make a separate, offline CPU supplement. Test a clean extraction before publishing it locally."""
from hashlib import sha256
import json
import platform
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE.relative_to(ROOT)
SWEEP = Path("runs/e6_trivia_v1")
OUTPUTS = ("e6_report.json", "by_seed.csv", "by_model.csv", "validation.json")
VERSIONS = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__}


def bundle():
    paths = [Path("configs/e6_trivia_sweep.json"), SWEEP / "plan.json", SWEEP / "judged/judges.json",
             Path("scripts/judge_agreement.py"), Path("scripts/local_baseline.py")]
    paths += [Path("src/introspect") / (m + ".py") for m in ("__init__", "answers", "integrity", "metrics", "tasks")]
    paths += [OUT / name for name in ("README.md", "verify.py", "annotations.csv", "pairs.jsonl",
                                      "labels.csv", "input_checks.json", "DECISIONS.md", "RUNS.md")]
    plan = json.loads((ROOT / SWEEP / "plan.json").read_text())
    for model in plan["config"]["models"]:
        folder = SWEEP / model.split("/")[-1] / "trivia"
        for seed in plan["config"]["sampling_seeds"]:
            for ext in ("jsonl", "settings.json", "summary.json", "per_question.json"):
                paths.append(folder / f"t1.0_s{seed}.{ext}")
    content = {str(p): (ROOT / p).read_bytes() for p in paths}
    data = Path("data/review_v1/trivia_eval.jsonl")
    wanted = set(plan["qids"]["trivia"])
    selected = [line for line in (ROOT / data).read_bytes().splitlines() if json.loads(line)["qid"] in wanted]
    if len(selected) != len(wanted):
        raise ValueError("Question count mismatch")
    content[str(data)] = b"\n".join(selected) + b"\n"
    for name in OUTPUTS:
        content["expected/" + name] = (HERE / name).read_bytes()
    # References to private planning notes and repository-only files stay plain text.
    # Link the reference tables so the results are readable before replay.
    def link(match):
        title, dest = match.groups()
        if dest in OUTPUTS:
            return f"[{title}](../../../expected/{dest})"
        if str((HERE / dest).resolve().relative_to(ROOT)) not in content:
            return f"{title} (full repository)"
        return match[0]

    for name in ("README.md", "DECISIONS.md", "RUNS.md"):
        key = str(OUT / name)
        content[key] = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, content[key].decode()).encode()
    content["replay.py"] = (HERE / "replay.py").read_bytes()
    content["requirements.txt"] = f"numpy=={numpy.__version__}\nscipy=={scipy.__version__}\n".encode()
    content["README.md"] = f"""# Reproduce the TriviaQA analysis on CPU

Use Python {VERSIONS['python']} with the packages in requirements.txt.
Run `python -B replay.py` from this directory. It checks input hashes, re-scores the
archived responses and verifies the tables against `expected/`. It needs no model,
credentials or network connection once the Python dependencies are installed.

Read [the results]({OUT}/README.md). Generated tables appear beside that file.
This extract contains only the evaluation questions in the plan and sampled responses
used for the analysis. The original plan and input checks describe the full source
files before filtering. The SHA256SUMS here covers the extracted subset. Inputs
are already joined, so skip the repository-specific preparation and packaging steps.
""".encode()
    content["SHA256SUMS"] = "".join(f"{sha256(b).hexdigest()}  {p}\n" for p, b in sorted(content.items())).encode()
    return content


def main():
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=work) as tmp:
        archive = Path(tmp) / "E6-replay.zip"
        with ZipFile(archive, "x") as z:
            for name, data in sorted(bundle().items()):
                z.writestr(ZipInfo("e6-replay/" + name), data, compress_type=ZIP_DEFLATED)
        with ZipFile(archive) as z:
            z.extractall(tmp)
        folder = Path(tmp) / "e6-replay"
        with (HERE / "replay.log").open("w") as log:
            subprocess.run([sys.executable, "-B", "replay.py"], cwd=folder, check=True, stdout=log)
        status = dict(archive=archive.name, sha256=sha256(archive.read_bytes()).hexdigest(),
                      versions=VERSIONS, byte_identical=list(OUTPUTS), gpu_hours=0)
        archive.replace(HERE / archive.name)
        (HERE / "replay_checks.json").write_text(json.dumps(status, indent=2) + "\n")
        print(status)


if __name__ == "__main__":
    main()
