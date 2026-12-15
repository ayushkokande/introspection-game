"""Join the hand labels to the frozen pair assignment without changing the original sweep."""
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "runs/e6_trivia_v1/judged"
FIELD = "label_same_1_or_0"


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    metadata = {}
    for kind in ("judge", "trivia"):
        files = (ROOT / "runs/e56_ops" / (kind + ".sha256")).read_text().splitlines()
        for line in files:
            digest, name = line.split("  ", 1)
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT) or sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(name)
        metadata[kind + "_source_files_verified"] = len(files)

    plan = json.loads((SOURCE.parent / "plan.json").read_text())
    if plan["config"] != json.loads((ROOT / "configs/e6_trivia_sweep.json").read_text()):
        raise ValueError("The config differs from the original sweep")
    sources = dict(plan["source_sha256"])
    sources["data/review_v1/trivia_eval.jsonl"] = plan["eval_sha256"]["trivia"]
    for name, digest in sources.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    metadata["evaluation_sha256"] = plan["eval_sha256"]["trivia"]
    metadata["sweep_code_files_verified"] = len(plan["source_sha256"])

    template = rows(SOURCE / "labels.csv")
    sheet = rows(HERE / "annotations.csv")
    annotations = {r["pair_id"]: r for r in sheet}
    if len(template) != 100 or len(sheet) != 100 or len(annotations) != 100:
        raise ValueError("Missing or duplicate pairs")
    if {r["pair_id"] for r in template} != set(annotations):
        raise ValueError("Pair ID sets differ")
    for r in template:
        item = annotations[r["pair_id"]]
        if r["split"] != item["split"] or item[FIELD] not in ("0", "1"):
            raise ValueError(r["pair_id"])
        r[FIELD] = item[FIELD]
    for split in ("dev", "test"):
        counts = Counter(r[FIELD] for r in template if r["split"] == split)
        if sum(counts.values()) != 50:
            raise ValueError("Wrong split sizes")
        metadata[split] = {"same": counts["1"], "different": counts["0"]}
    shutil.copyfile(SOURCE / "pairs.jsonl", HERE / "pairs.jsonl")
    with (HERE / "labels.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(template[0]))
        writer.writeheader()
        writer.writerows(template)
    metadata["annotation_sha256"] = sha256((HERE / "annotations.csv").read_bytes()).hexdigest()
    metadata["pairs"] = len(sheet)
    (HERE / "input_checks.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata)


if __name__ == "__main__":
    main()
