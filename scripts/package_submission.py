"""Build the offline ARC course submission from a narrow list of inputs."""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
REVIEW = Path('analysis/hypothesis_review')
SWEEP = Path('runs/arc_formats_v1_ginkgo')
TRAIN = Path('runs/arc_formats_rl_v1_ginkgo')
FOLLOW = REVIEW / 'followup'
PAPER = REVIEW / 'paper'
OUT = ROOT / 'dist/Agreement-and-accuracy-code.zip'


def sources():
    yield Path('pyproject.toml')
    yield Path('configs/arc_formats_sweep.json')
    yield Path('runs/agreement_sweep_v1_loose/provenance.json')
    for name in ('__init__', 'answers', 'data', 'generate', 'integrity', 'lora', 'metrics', 'tasks'):
        yield Path(f'src/introspect/{name}.py')
    for name in ('agreement_sweep', 'arc_formats_report', 'arc_rl_report', 'grpo', 'grpo_mix',
                 'local_baseline', 'loose_reader', 'post_agreement', 'prepare_arc_formats'):
        yield Path(f'scripts/{name}.py')
    for name in ('answers', 'arc_formats', 'extra_rewards', 'local_baseline', 'loose_reader', 'metrics', 'tasks'):
        yield Path(f'tests/test_{name}.py')
    for name in ('evidence', 'audit', 'tests_review', 'verify'):
        yield REVIEW / f'{name}.py'
    for name in ('exposure.json', 'validation.json', 'greedy.csv', 'unanimity.csv', 'partition.csv',
                 'unanimity_by_seed.csv', 'error_rates.csv', 'scale.csv', 'boxes.csv',
                 'probes.csv', 'health.csv', 'contrasts.csv', 'training.csv'):
        yield REVIEW / 'results' / name
    for name in ('analyze.py', 'prepare.py', 'verify.py', 'control_plan.json', 'summary.json',
                 'transitions.csv', 'controls.csv'):
        yield FOLLOW / name
    for name in ('paper.tex', 'references.bib', 'iclr2027_conference.bst', 'iclr2027_conference.sty',
                 'check_paper.py', 'make_figures.py', 'audit_prose.py', 'figure_data.json',
                 'figures/paired.pdf', 'figures/reversals.pdf', 'figures/training.pdf'):
        yield PAPER / name
    for split in ('train', 'eval'):
        yield Path(f'data/review_v1/arc_{split}.jsonl')
    data = Path('data/arc_formats_v1')
    yield data / 'MANIFEST'
    yield data / 'provenance.json'
    yield SWEEP / 'e4_report.json'
    yield SWEEP / 'plan.json'
    yield TRAIN / 'arc_rl_report.json'
    cfg = json.loads((ROOT / 'configs/arc_formats_sweep.json').read_text())
    for model in cfg['models']:
        slug = model.split('/')[-1]
        yield SWEEP / 'revisions' / (slug + '.json')
        for task in cfg['tasks']:
            folder = SWEEP / slug / task
            yield folder / 'greedy.jsonl'
            for seed in cfg['sampling_seeds']:
                for suffix in ('jsonl', 'settings.json', 'per_question.json', 'meta.json'):
                    yield folder / f't1.0_s{seed}.{suffix}'
    for task in cfg['tasks']:
        for split in ('train', 'eval'):
            yield data / f'{task}_{split}.jsonl'
        for suffix in ('json', 'jsonl'):
            yield TRAIN / f'base-{task}/eval_base.{suffix}'
    for path in sorted((ROOT / TRAIN).glob('arc*-*-s[0-4]/args.json')):
        d = path.parent.relative_to(ROOT)
        if '-mix' in d.name:
            yield d.with_suffix('.mix.json')
        for name in ('args.json', 'run_identity.json', 'provenance.json', 'train_log.jsonl',
                     'probe_log.jsonl', 'samples.jsonl', 'eval_final.json', 'eval_final.jsonl'):
            yield d / name
        for step in range(0, 33, 8):
            for suffix in ('json', 'jsonl'):
                yield d / f'probe/eval_step{step:03d}.{suffix}'
    for path in sorted((ROOT / TRAIN).glob('*/post/t1_s0.per_question.json')):
        for name in ('greedy.jsonl', 't1_s0.jsonl', 't1_s0.meta.json', 't1_s0.per_question.json'):
            yield path.parent.relative_to(ROOT) / name
    for seed in (2, 3, 4):
        for name in ('args.json', 'provenance.json', 'train_log.jsonl', 'samples.jsonl', 'eval_final.jsonl'):
            yield FOLLOW / f'runs/arcyn-format-s{seed}' / name


def contents(path):
    file = ROOT / path
    if file.is_symlink() or not file.resolve().is_relative_to(ROOT):
        raise ValueError(path)
    if path.parent == REVIEW / 'results' and path.name in ('health.csv', 'probes.csv', 'training.csv', 'contrasts.csv'):
        # Keep only ARC rows used in the paper. The repository also contains unrelated pilots.
        with file.open() as f:
            rows = list(csv.DictReader(f))
        out = io.StringIO()
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(r for r in rows if r.get('path', '').startswith(str(TRAIN) + '/') or r.get('split') == 'eval')
        return out.getvalue().encode()
    if SWEEP in path.parents and path.name.endswith('.meta.json'):
        # Replace the original machine's absolute cache prefix with the pinned model name.
        meta = json.loads(file.read_text())
        meta['model'] = 'Qwen/' + path.parent.parent.name
        return json.dumps(meta, indent=2).encode()
    return file.read_bytes()


def main():
    OUT.parent.mkdir(exist_ok=True)
    files = {p: p for p in sources()}
    for name in ('README.md', 'replay.py'):
        files[Path(name)] = Path('submission') / name
    tmp = OUT.with_suffix('.zip.tmp')
    hashes = []
    with ZipFile(tmp, 'w') as archive:
        for name, source in sorted(files.items()):
            data = contents(source)
            if any(s in data for s in (b'/Users/', b'/root/.cache/', b'/workspace/', b'RUNPOD_API_KEY')):
                raise ValueError(f'Check machine-specific information in {source}')
            hashes.append(f'{hashlib.sha256(data).hexdigest()}  {name}\n')
            archive.writestr(ZipInfo('agreement/' + str(name)), data, compress_type=ZIP_DEFLATED, compresslevel=6)
        archive.writestr(ZipInfo('agreement/SHA256SUMS'), ''.join(hashes), compress_type=ZIP_DEFLATED)
    with ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError('Invalid archive')
    tmp.replace(OUT)
    print(f'{OUT.name}: {len(files)} files and manifest, {OUT.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
