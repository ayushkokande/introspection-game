"""Build an updated copy of the code ZIP alongside the weight package."""
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[2] / "dist/Agreement-and-accuracy-code.zip"
NEW = HERE / "release/Agreement-code.zip"

HOW = """## Load the trained checkpoints

For a live model evaluation, unpack the companion `Agreement-checkpoints.zip` alongside this code archive. Both archives have their own top-level directory. The checkpoint package contains all final ARC adapters, the extra self-certainty adapters, held-out questions, the project's loader and the evaluation code. No training is required. For example, from `agreement/` run the following commands in a separate Python 3.12 environment.

```bash
cd ../agreement-checkpoints
python -B evaluate.py --verify
python -m pip install -r requirements.txt
python -B evaluate.py --run arcyn-vote-s0 --out results/example
```

The first run downloads the public, frozen Qwen model at the specified revision. Read the companion README for offline use and full evaluation. Its `inventory.csv` records the training condition, seed, model revision and reference score. The original review tables describe which files were local at the time of the audit. The original ARC adapters were subsequently recovered and verified. You can still reproduce the published comparisons from the saved answers in this code archive alone.

"""

def revise(name, raw):
    if name == "README.md":
        text = raw.decode()
        start = text.index("The original adapters are unavailable")
        end = text.index("The [Qwen2.5", start)
        text = text[:start] + text[end:]
        return text.replace("## Optional GPU training", HOW + "## Optional GPU training").encode()
    if name == "analysis/hypothesis_review/paper/paper.tex":
        text = raw.decode()
        start = text.index("We retained adapters for the three additional")
        end = text.index("Our checks use saved responses", start)
        return (text[:start] + "The companion checkpoint archive contains the final LoRA adapters for all ARC runs.\n"
                "Its evaluator loads the matching frozen model and applies each adapter without retraining.\n"
                + text[end:]).encode()
    return raw


def main():
    NEW.parent.mkdir(exist_ok=True)
    temp = NEW.with_suffix(".zip.partial")
    hashes = []
    with ZipFile(OLD) as old, ZipFile(temp, "w") as new:
        entries = old.read("agreement/SHA256SUMS").decode().splitlines()
        for line in entries:
            h, name = line.split("  ", 1)
            data = old.read("agreement/"+name)
            if hashlib.sha256(data).hexdigest() != h:
                raise ValueError(name)
            data = revise(name, data)
            hashes.append(hashlib.sha256(data).hexdigest()+"  "+name+"\n")
            new.writestr(ZipInfo("agreement/"+name), data, compress_type=ZIP_DEFLATED, compresslevel=6)
        new.writestr(ZipInfo("agreement/SHA256SUMS"), "".join(hashes), compress_type=ZIP_DEFLATED)
    with ZipFile(temp) as z:
        if z.testzip() is not None:
            raise ValueError("Invalid code ZIP")
    temp.replace(NEW)
    print(NEW.name,NEW.stat().st_size,"bytes")


if __name__=="__main__":
    main()
