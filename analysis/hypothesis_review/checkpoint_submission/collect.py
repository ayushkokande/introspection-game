"""Retrieve only the original ARC adapters from the approved project host.

Usage: python -B collect.py REMOTE_RUN_DIR -- ssh [pinned SSH options] user@host
The remote side only reads files. A retry skips adapter files already verified.
"""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / 'runs/arc_formats_rl_v1_ginkgo'
DEST = HERE / 'backup'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def collect(remote, ssh):
    if not ssh or ssh[0] != 'ssh':
        raise ValueError('Expected an SSH command including the destination')
    expected = {}
    for path in sorted(RUNS.glob('*/args.json')):
        if json.loads(path.read_text())['cmd'] != 'train':
            continue
        name = path.parent.name
        if not re.fullmatch(r'arc(2|4|yn)-[a-z0-9]+-s[0-9]+', name):
            raise ValueError(name)
        identity = path.parent / 'post/identity.json'
        expected[name+'/lora.pt'] = (json.loads(identity.read_text())['adapter_sha256']
                                     if identity.is_file() else None)
    if not expected:
        raise ValueError('Missing local run identities')
    DEST.mkdir(exist_ok=True)
    cd = 'cd ' + shlex.quote(remote) + ' && '
    manifest = subprocess.check_output(ssh + [cd + 'sha256sum ' + shlex.join(expected)], text=True)
    remote_hashes = {}
    for line in manifest.splitlines():
        digest, name = line.split(maxsplit=1)
        if name not in expected or name in remote_hashes or not re.fullmatch('[a-f0-9]{64}',digest):
            raise ValueError(line)
        if expected[name] and expected[name] != digest:
            raise ValueError('Historical evaluation digest differs for '+name)
        remote_hashes[name] = digest
    if remote_hashes.keys() != expected.keys():
        raise ValueError('Incomplete remote manifest')
    target = DEST / 'SHA256SUMS'
    if target.exists() and target.read_text() != manifest:
        raise ValueError('Backup already exists with different checksums')
    if not target.exists():
        target.write_text(manifest)
    print(len(expected),'remote hashes verified against',sum(bool(v) for v in expected.values()),
          'available post-training identities',flush=True)
    pending = []
    for name, digest in remote_hashes.items():
        p = DEST/name
        if not p.exists():
            pending.append(name)
        elif sha(p) != digest:
            raise ValueError('A previous backup differs: '+name)
    if not pending:
        return
    stream = subprocess.Popen(ssh + [cd + 'tar -cf - -- ' + shlex.join(pending)],stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=stream.stdout,mode='r|',bufsize=1024*1024) as z:
            for member in z:
                if member.name not in pending or not member.isfile() or not 0 < member.size < 2**30:
                    raise ValueError(member.name)
                out = DEST/member.name
                out.parent.mkdir(exist_ok=True)
                part = out.with_suffix('.pt.part')
                digest = hashlib.sha256()
                with z.extractfile(member) as src, part.open('wb') as dst:
                    while chunk := src.read(1024*1024):
                        digest.update(chunk)
                        dst.write(chunk)
                if digest.hexdigest() != remote_hashes[member.name]:
                    raise ValueError('Corrupt download: '+member.name)
                part.rename(out)
                pending.remove(member.name)
                print('Verified',member.name,'remaining',len(pending),flush=True)
        stream.stdout.read()
        if stream.wait() or pending:
            raise RuntimeError('Transfer did not complete')
    finally:
        if stream.poll() is None:
            stream.terminate()
            stream.wait()


if __name__ == '__main__':
    if len(sys.argv)<5 or sys.argv[2]!='--':
        raise SystemExit(__doc__)
    collect(sys.argv[1],sys.argv[3:])
