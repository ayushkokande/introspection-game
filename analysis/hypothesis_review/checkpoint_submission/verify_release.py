"""Read the finished ZIPs and run the grader's example offline in a clean directory."""
from collections import Counter
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from evaluate import digest

HERE = Path(__file__).resolve().parent
RELEASE = HERE / "release"
CHECKS = HERE / "checks"
CHECKS.mkdir(exist_ok=True)
files = [RELEASE / f"Agreement-{name}.zip" for name in ("checkpoints", "code")]
env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4")
env.pop("PYTHONPATH", None)
with tempfile.TemporaryDirectory(dir=CHECKS) as dest:
    env["TMPDIR"] = dest
    with ZipFile(files[0]) as z:
        if len(z.namelist())!=len(set(z.namelist())) or not all(
                n.startswith("agreement-checkpoints/") and ".." not in Path(n).parts for n in z.namelist()):
            raise ValueError("Unexpected ZIP paths")
        z.extractall(dest)
    root = Path(dest) / "agreement-checkpoints"
    def check(*args):
        return subprocess.check_output([sys.executable,"-B","evaluate.py",*args],
                                       cwd=root,env=env,text=True)
    print(check("--verify"),flush=True)
    runs = json.loads((root/"manifest.json").read_text())
    assert {line.split()[0] for line in check("--list").splitlines()} == runs.keys()
    assert (root/"SHA256SUMS").read_bytes()==(HERE/"agreement-checkpoints/SHA256SUMS").read_bytes()
    print(check("--run","arcyn-vote-s0","--offline","--out","results/example"),flush=True)
    result=json.loads((root/"results/example/comparison.json").read_text())
    assert result["matching_keys"] == result["evaluated"] == 1
    assert result["device"]=="cpu"
    with ZipFile(files[1]) as z:
        assert "Agreement-checkpoints.zip" in z.read("agreement/README.md").decode()
        assert z.testzip() is None
        for p in [*root.glob("src/introspect/*.py"),root/"scripts/grpo.py"]:
            assert p.read_bytes()==z.read("agreement/"+str(p.relative_to(root)))
    loads=json.loads((HERE/"loading_checks.json").read_text())
    assert loads.keys()==runs.keys()
    assert all(v["device"]=="cpu" and v["finite"] and v["max_logit_change"]>0 for v in loads.values())
    record=dict(adapters=len(runs),groups=dict(Counter(r["group"] for r in runs.values())),
                post_identity_matches=sum(r["post_identity_matched"] for r in runs.values()),
                device="cpu",gpu_hours=0,forward_checks=len(loads),example=result,
                packages={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in files})
    (RELEASE/"SHA256SUMS").write_text("".join(f"{v['sha256']}  {n}\n" for n,v in record["packages"].items()))
    (HERE/"verification.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2))
