"""Create the local course checkpoint distribution from verified, completed runs."""
import csv
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

import torch
from safetensors.torch import load_file, save_file

from evaluate import digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REVIEW = HERE.parent
PACK = HERE / "agreement-checkpoints"
OUT = HERE / "release"
BACKUP = HERE / "backup"
E4 = ROOT / "runs/arc_formats_rl_v1_ginkgo"
E5 = ROOT / "runs/e5_certainty_rl_v1"
FORMAT = REVIEW / "followup/runs"
OPS = ROOT / "runs/e56_ops"
DATA = ROOT / "data/arc_formats_v1"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import grpo
from introspect.tasks import read_key

CODE = ["scripts/grpo.py"] + [f"src/introspect/{f}.py" for f in
                               ("__init__", "answers", "generate", "integrity", "lora", "tasks")]
INPUTS = [f"{task}_eval.jsonl" for task in ("arcyn", "arc2", "arc4")]


def require(test, label):
    if not test:
        raise ValueError(label)


def read(p):
    return json.loads(p.read_text())


def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s]


def checksums(p):
    return {str(Path(name)): h for h, name in (s.split(maxsplit=1) for s in p.read_text().splitlines())}


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def data_files():
    for rel in CODE:
        copy(ROOT / rel, PACK / rel)
    for name in INPUTS:
        copy(DATA / name, PACK / "data" / name)
    for name in ("evaluate.py", "requirements.txt", "README.md"):
        copy(HERE / name, PACK / name)


def source_files():
    remote = checksums(BACKUP / "SHA256SUMS")
    follow = checksums(FORMAT / "SHA256SUMS")
    original = {p.parent.name for p in E4.glob("*/args.json") if read(p)["cmd"] == "train"}
    require({n + "/lora.pt" for n in original} == set(remote), "Incomplete E4 copy")
    for name in sorted(original):
        rel = name + "/lora.pt"
        yield "E4", E4 / name, BACKUP / rel, remote[rel]
    for seed in (2, 3, 4):
        name = f"arcyn-format-s{seed}"
        rel = name + "/lora.pt"
        yield "Format", FORMAT / name, FORMAT / rel, follow[rel]
    for size in ("1.5b", "3b"):
        for seed in range(5):
            name = f"arc4-certainty-{size}-s{seed}"
            original = OPS / f"results-{size}" / name / "lora.pt"
            yield "E5", E5 / name, E5 / name / "lora.pt", digest(original)


def export_run(group, folder, source, source_hash):
    name = folder.name
    args = read(folder / "args.json")
    prov = read(folder / "provenance.json")
    task = args["task"]
    reward = args["reward"]
    size = args["model"].split("-")[-2].lower()
    seed = args["seed"]
    if reward == "mix":
        reward += str(read(folder.with_suffix(".mix.json"))["gold_per_batch"])
    tag = f"-{size}" if group == "E5" else ""
    require(name == f"{task}-{reward}{tag}-s{seed}" and Path(args["out"]).name == name, name)
    require(args["cmd"] == "train" and args["steps"] == 32, name)
    require([r["step"] for r in rows(folder / "train_log.jsonl")] == list(range(1, args["steps"]+1)), name)
    require(all(digest(PACK / rel) == prov["code"][rel] for rel in CODE), f"Code differs in {name}")
    split = f"{task}_eval.jsonl"
    require(digest(PACK / "data" / split) == prov["data"][split], f"Questions differ in {name}")
    require(digest(source) == source_hash, f"Source checksum differs in {name}")
    identity = folder / "post/identity.json"
    if identity.exists():
        info = read(identity)
        require(info["adapter_sha256"] == source_hash and info["model"] == args["model"]
                and info["task"] == task, f"Post-training checksum differs in {name}")
    pin = (OPS / f"results-{size}" / f"{size}-revision.json" if group == "E5" else
           ROOT / "runs/arc_formats_v1_ginkgo/revisions" / (args["model"].split("/")[-1]+".json"))
    require(read(pin)["model"] == args["model"], pin)
    revision = read(pin)["revision"]
    state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    require(state and all(k.endswith((".lora_A", ".lora_B")) and v.dtype == torch.float32 and
                          torch.isfinite(v).all() for k,v in state.items()), name)
    require(any(v.count_nonzero() for k,v in state.items() if k.endswith(".lora_B")), name)
    target = PACK / "weights" / (name + ".safetensors")
    save_file(state, str(target), metadata={"run":name, "base":args["model"], "revision":revision,
                                           "source_sha256":source_hash})
    exported = load_file(str(target))
    require(set(exported) == set(state) and all(x.dtype == exported[k].dtype and
            torch.equal(x.view(torch.uint8), exported[k].view(torch.uint8)) for k,x in state.items()),
            f"Tensor round trip failed for {name}")
    old = rows(folder / "eval_final.jsonl")
    questions = {r["qid"]:r["gold"] for r in rows(DATA / split)}
    reference = {r["qid"]:r["key"] for r in old}
    require(len(old)==len(reference)==len(questions)==args["eval_n"] and questions.keys()==reference.keys(), name)
    require(all(read_key(r["text"],task)==r["key"] and
                r["correct"] == (r["key"]==questions[r["qid"]]) for r in old), name)
    excluded = [] if group == "E5" else read(REVIEW / "results/exposure.json")[task]["eval_ids"]
    require(set(excluded)<=questions.keys(), name)
    cohort = [r["correct"] for r in old if r["qid"] not in excluded]
    entry = {k:args[k] for k in ("model","task","seed","steps","lora_r","lora_alpha","eval_n","eval_batch")}
    entry.update(group=group, reward=reward, revision=revision,
                 revision_source="sampling pin" if group=="E4" else "training setup",
                 max_new_tokens=args["max_new_tokens"] or grpo.MAX_NEW[task],
                 exclude_from_report=excluded, report_n=len(cohort), report_accuracy=sum(cohort)/len(cohort),
                 source_sha256=source_hash, post_identity_matched=identity.is_file(), sha256=digest(target),
                 tensors=len(state), packages=prov["packages"])
    return name, entry, reference


def prepare():
    torch.set_num_threads(1)
    (PACK / "weights").mkdir(exist_ok=True, parents=True)
    data_files()
    runs, answers = {}, {}
    for args in source_files():
        name, info, ref = export_run(*args)
        require(name not in runs, name)
        runs[name] = info
        answers[name] = ref
        print("Verified tensors and reference:",name,flush=True)
    require(len(runs)==55 and len({v["sha256"] for v in runs.values()})==len(runs), "Incomplete package")
    require({p.stem for p in (PACK/"weights").glob("*.safetensors")} == set(runs), "Unexpected weights")
    (PACK / "manifest.json").write_text(json.dumps(runs,indent=2,sort_keys=True)+"\n")
    (PACK / "reference.json").write_text(json.dumps(answers,indent=2,sort_keys=True)+"\n")
    fields = ["run","group","task","reward","model","seed","steps","report_n","report_accuracy",
              "revision","revision_source","source_sha256","post_identity_matched","sha256"]
    with (PACK / "inventory.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        w.writeheader()
        for name, info in sorted(runs.items()):
            w.writerow(dict(run=name,**info))
    support = CODE + ["data/"+name for name in INPUTS] + [
        "evaluate.py","requirements.txt","README.md","manifest.json","inventory.csv","reference.json"]
    files = sorted(support + ["weights/"+n+".safetensors" for n in runs])
    for rel in support:
        raw = (PACK/rel).read_bytes()
        require(not any(s in raw for s in (b"/Users/",b"/workspace/",b"RUNPOD_API_KEY",b"/root/.ssh/")),rel)
    (PACK / "SHA256SUMS").write_text("".join(f"{digest(PACK/f)}  {f}\n" for f in files))
    return files + ["SHA256SUMS"]


def pack(files):
    OUT.mkdir(exist_ok=True)
    dest = OUT / "Agreement-checkpoints.zip"
    tmp = dest.with_suffix(".zip.partial")
    with ZipFile(tmp, "w") as z:
        for f in files:
            z.writestr(ZipInfo(PACK.name+"/"+f), (PACK/f).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=1)
    print("Checking compressed archive",flush=True)
    with ZipFile(tmp) as z:
        require(z.testzip() is None and len(z.namelist()) == len(files),"ZIP checksum")
    tmp.replace(dest)
    print(dest.name, dest.stat().st_size, "bytes",flush=True)


if __name__=="__main__":
    pack(prepare())
