"""Run from the extracted replay directory. Only CPU evaluation uses the archived samples."""
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = Path("analysis/hypothesis_review/e6")


def main():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Archive input mismatch in {name}")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(["src", "scripts"]))
    for args in (["scripts/judge_agreement.py", "evaluate", "--out", str(OUT)],
                 [str(OUT / "verify.py")]):
        subprocess.run([sys.executable, "-B", *args], cwd=ROOT, env=env, check=True)
    for ref in sorted((ROOT / "expected").iterdir()):
        if ref.read_bytes() != (ROOT / OUT / ref.name).read_bytes():
            raise ValueError(f"{ref.name} differs from the reference. Check dependency versions.")
        print("Matched", ref.name)


if __name__ == "__main__":
    main()
