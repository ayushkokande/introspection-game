"""Package audited data and source into a new self-contained archive, excluding private notes and old outputs."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'dist/introspection-review-v1.tar.gz')
    ap.add_argument('--bundle-name', default='introspection-review-v1')
    ap.add_argument('--guide', default='docs/run-preparation.md')
    args = ap.parse_args()
    if Path(args.bundle_name).name != args.bundle_name:
        raise SystemExit('bundle name must be a directory name')
    if args.out.exists():
        raise SystemExit(f'refusing to overwrite {args.out}')
    paths = [ROOT / 'pyproject.toml', ROOT / 'README.md', ROOT / args.guide]
    for pattern in ('src/**/*.py', 'scripts/*.py', 'scripts/slurm/*.sbatch',
                    'tests/*.py', 'configs/*.yaml', 'configs/*.json', 'data/review_v1/*'):
        paths.extend(p for p in ROOT.glob(pattern) if p.is_file())
    with tempfile.TemporaryDirectory(prefix='introspection-package-') as temp:
        bundle = Path(temp) / args.bundle_name
        for p in sorted(set(paths)):
            dest = bundle / p.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
        files = sorted(p for p in bundle.rglob('*') if p.is_file())
        (bundle / 'BUNDLE_MANIFEST').write_text(''.join(
            f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(bundle)}\n' for p in files))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.out, 'w:gz') as archive:
            archive.add(bundle, arcname=bundle.name)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.out.with_suffix(args.out.suffix + '.sha256').write_text(f'{digest}  {args.out.name}\n')
    print(f'{args.out}: {args.out.stat().st_size:,} bytes; sha256 {digest}')


if __name__ == '__main__':
    main()
