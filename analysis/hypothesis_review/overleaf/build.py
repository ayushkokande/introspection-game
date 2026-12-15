"""Compile the revision, then rebuild both delivery formats in isolated directories."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import hashlib
import json
import re
import shutil
import subprocess
import sys
import fitz

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
ASSETS = ["iclr2027_conference.bst", "iclr2027_conference.sty",
          "figures/paired.pdf", "figures/reversals.pdf", "figures/training.pdf"]
FILES = ["main.tex", "study.tex", "references.bib", "studies.bib"] + ASSETS


def compile_project(folder):
    out = folder / "build"
    out.mkdir(exist_ok=True)
    with (out / "typeset.log").open("w") as output:
        subprocess.run(["tectonic", "--keep-logs", "--keep-intermediates", "--outdir", "build", "main.tex"],
                       cwd=folder, check=True, stdout=output, stderr=subprocess.STDOUT)
    log = (out / "typeset.log").read_text() + (out / "main.log").read_text()
    assert not re.search(r"warning:|LaTeX Warning|Overfull|Underfull|undefined references|Missing character", log, re.I)
    return out / "main.pdf"


def page_checks(pdf):
    result = []
    with fitz.open(pdf) as doc:
        assert len(doc) == 8
        for page in doc:
            body = [b for b in page.get_text("blocks") if 60 < b[1] < 747]
            assert body and all(b[0] > 101 and b[2] < 514 and b[3] < 733 for b in body), page.number
            text = page.get_text()
            assert "??" not in text and "\ufffd" not in text
            if page.number:
                assert "[Results on" not in text and "[When can" not in text
            else:
                assert "[Results on" in text and "[When can" in text
            result.append(hashlib.sha256(page.get_pixmap(matrix=fitz.Matrix(1.6,1.6)).samples).hexdigest())
    return result


def pack():
    BUILD.mkdir(exist_ok=True)
    for script in ("group_counts.py", "check_results.py"):
        subprocess.run([sys.executable, "-B", script], cwd=HERE, check=True)
    pdf = compile_project(HERE)
    pages = page_checks(pdf)
    source = (HERE / "study.tex").read_text()
    bib = (BUILD / "main.bbl").read_text()
    assert bib.count(r"\bibitem[") == 16
    # Self-contained after the abstract, for the pre-existing project with its figures and style.
    body = source.split(r"\bibliography{")[0] + bib + "\n\\endgroup\n\\end{document}\n"
    package = HERE / "When-Agreement-Becomes-the-Reward.zip"
    with TemporaryDirectory(dir=BUILD) as tmpdir:
        tmp = Path(tmpdir)
        archive = tmp / package.name
        with ZipFile(archive, "x") as z:
            for name in FILES:
                z.writestr(ZipInfo(name), (HERE / name).read_bytes(), compress_type=ZIP_DEFLATED)
        with ZipFile(archive) as z:
            assert z.testzip() is None
            z.extractall(tmp / "zip")
        assert pages == page_checks(compile_project(tmp / "zip"))
        old = (HERE.parent / "paper" / "paper.tex").read_text()
        prefix = old.split(r"\end{abstract}")[0] + "\\end{abstract}\n\n"
        single = tmp / "body"
        for path in ASSETS:
            (single / path).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(HERE.parent / "paper" / path, single / path)
        (single / "main.tex").write_text(prefix + body)
        assert pages == page_checks(compile_project(single))
        archive.replace(package)
    shutil.copyfile(pdf, HERE / "When-Agreement-Becomes-the-Reward.pdf")
    (HERE / "after-abstract.tex").write_text(body)
    status = {"pages": len(pages), "tables": source.count(r"\begin{table}"),
              "figures": source.count(r"\begin{figure}"), "references": bib.count(r"\bibitem["),
              "zip_equal_render": True, "after_abstract_equal_render": True, "typesetter_warnings": 0,
              "zip_sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
              "page_hashes": pages, "gpu_hours": 0}
    (HERE / "build_checks.json").write_text(json.dumps(status, indent=2) + "\n")
    subprocess.run(["pdftoppm", "-scale-to", "816", "-png", str(pdf), str(BUILD / "read")], check=True)
    print("Verified source ZIP and the replacement body against the same rendered pages.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    pack()
