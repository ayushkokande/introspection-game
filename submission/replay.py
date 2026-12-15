"""Recompute the paper's ARC comparisons offline in a temporary working copy."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
REVIEW = Path('analysis/hypothesis_review')
SWEEP = Path('runs/arc_formats_v1_ginkgo')
TRAIN = Path('runs/arc_formats_rl_v1_ginkgo')


def check_file(a, b):
    """Allow for small differences in floating point arithmetic across platforms."""
    def check(x, y):
        if isinstance(x, dict):
            assert x.keys() == y.keys(), a
            for k in x:
                check(x[k], y[k])
        elif isinstance(x, list):
            assert len(x) == len(y), a
            for v, w in zip(x, y):
                check(v, w)
        elif x != y:
            np.testing.assert_allclose(float(x), float(y), rtol=1e-9, atol=1e-12, err_msg=str(a))
    if a.suffix == '.csv':
        with a.open() as f, b.open() as g:
            check(list(csv.DictReader(f)), list(csv.DictReader(g)))
    else:
        check(json.loads(a.read_text()), json.loads(b.read_text()))


def replay(work, paper):
    def run(*args):
        subprocess.run([sys.executable, '-B', *args], cwd=work, check=True,
                       env=dict(os.environ, PYTHONPATH=os.pathsep.join(('src', 'scripts'))))

    manifest = (ROOT / 'SHA256SUMS').read_text().splitlines()
    for line in manifest:
        digest, name = line.split('  ', 1)
        path = ROOT / name
        assert path.resolve().is_relative_to(ROOT) and '..' not in Path(name).parts and not Path(name).is_absolute()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        dest = work / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    print(f'Checked {len(manifest)} files. Rebuilding the question formats.', flush=True)
    run('scripts/prepare_arc_formats.py')
    for path in (ROOT / 'data/arc_formats_v1').glob('*.jsonl'):
        assert path.read_bytes() == (work / path.relative_to(ROOT)).read_bytes(), path
    run('scripts/arc_formats_report.py', '--root', SWEEP)
    run('scripts/arc_rl_report.py', '--root', TRAIN, '--stage1', SWEEP / 'Qwen2.5-1.5B-Instruct')
    check_file(ROOT / SWEEP / 'e4_report.json', work / SWEEP / 'e4_report.json')
    check_file(ROOT / TRAIN / 'arc_rl_report.json', work / TRAIN / 'arc_rl_report.json')
    # The full historical audit also handles other datasets. Run its ARC checks only.
    run('-c', """
import sys
sys.path.insert(0, 'analysis/hypothesis_review')
import audit
from evidence import RL, load, table
audit.report = load(RL / 'arc_rl_report.json')
for path in sorted(RL.glob('*/args.json')):
    audit.run(path.parent)
assert len(audit.health) == 42
assert all(all(row == v[0] for row in v) for v in audit.first.values())
table('health.csv', audit.health)
table('probes.csv', audit.curves)
audit.contrasts()
""")
    for mode in ('greedy', 'unanimity', 'scale'):
        run(REVIEW / 'tests_review.py', mode)
    run('-c', "import sys; sys.path.insert(0, 'analysis/hypothesis_review'); import verify; verify.tests(); verify.boxes()")
    run(REVIEW / 'followup/analyze.py')
    run(REVIEW / 'followup/verify.py')
    run(REVIEW / 'paper/make_figures.py')
    for name in ('health', 'probes', 'contrasts', 'greedy', 'partition', 'unanimity',
                 'unanimity_by_seed', 'scale', 'error_rates', 'boxes'):
        rel = REVIEW / 'results' / f'{name}.csv'
        check_file(ROOT / rel, work / rel)
    for name in ('followup/controls.csv', 'followup/summary.json', 'followup/transitions.csv', 'paper/figure_data.json'):
        check_file(ROOT / REVIEW / name, work / REVIEW / name)
    print('Matched both original reports, 10 tables, all five Format pairs, retention checks and all three figures’ data.')
    if paper:
        src = work / REVIEW / 'paper'
        (src / 'build').mkdir(exist_ok=True)
        subprocess.run(['tectonic', '--keep-logs', '--keep-intermediates', '--outdir', 'build', 'paper.tex'],
                       cwd=src, check=True)
        shutil.copyfile(src / 'build/paper.pdf', src / 'paper.pdf')
        run(REVIEW / 'paper/check_paper.py')
        shutil.copyfile(src / 'paper.pdf', ROOT / 'rebuilt-paper.pdf')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O so the checks are enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', action='store_true', help='Also compile with Tectonic and check with PyMuPDF.')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        replay(Path(tmp).resolve(), args.paper)
