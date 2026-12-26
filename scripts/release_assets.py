"""Download and safely install the checksum-pinned public checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def install(archive, manifest, root):
    root = Path(root).resolve()
    if sha256(archive) != manifest['archive']['sha256']:
        raise ValueError('Archive SHA256 mismatch; no files installed')
    expected = {m['path']: m for m in manifest['models']}
    seen = set()
    with tempfile.TemporaryDirectory(prefix='soccer-checkpoints-') as temporary:
        staged = {}
        with tarfile.open(archive, 'r:gz') as source:
            for member in source.getmembers():
                path = PurePosixPath(member.name)
                if path.is_absolute() or '..' in path.parts or not member.isfile():
                    raise ValueError('Unsafe archive member: ' + member.name)
                if member.name in seen:
                    raise ValueError('Duplicate archive member: ' + member.name)
                seen.add(member.name)
                if member.name not in expected:
                    if member.name not in ('notices/LICENSE', 'notices/THIRD_PARTY_NOTICES.md',
                                           'notices/LICENSE.humanoid_kick.txt'):
                        raise ValueError('Unexpected archive member: ' + member.name)
                    continue
                model = expected[member.name]
                if member.size != model['bytes']:
                    raise ValueError('Checkpoint size mismatch: ' + member.name)
                target = Path(temporary) / path.name
                with source.extractfile(member) as inp, target.open('wb') as out:
                    shutil.copyfileobj(inp, out)
                if sha256(target) != model['sha256']:
                    raise ValueError('Checkpoint SHA256 mismatch: ' + member.name)
                staged[member.name] = target
        if set(staged) != set(expected):
            raise ValueError('Archive is missing a checkpoint')
        # Validate all files and destinations before installing any checkpoint.
        for name in expected:
            target = root / name
            if target.resolve() != root / name:
                raise ValueError('Checkpoint destination contains a symlink')
            if target.exists() and sha256(target) != expected[name]['sha256']:
                raise ValueError('Refusing to overwrite a different checkpoint: ' + name)
        for name, source in staged.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(source, target)
    return sorted(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='use an existing release archive offline')
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--best', action='store_true',
                        help='install the 84.64%% off checkpoint and its inference weights')
    choice.add_argument('--d-20486', action='store_true',
                        help='install the previous 79.07%% D checkpoint')
    args = parser.parse_args()
    filename = 'checkpoints.json'
    if args.best:
        filename = 'checkpoint_20486_off.json'
    elif args.d_20486:
        filename = 'checkpoint_20486.json'
    manifest = json.loads((ROOT / 'artifacts' / filename).read_text())
    if args.archive:
        installed = install(args.archive, manifest, ROOT)
    else:
        with tempfile.TemporaryDirectory(prefix='soccer-download-') as temporary:
            archive = Path(temporary) / manifest['archive']['name']
            print('Downloading ' + manifest['archive']['url'], flush=True)
            with urllib.request.urlopen(manifest['archive']['url'], timeout=120) as inp, archive.open('wb') as out:
                shutil.copyfileobj(inp, out)
            installed = install(archive, manifest, ROOT)
    print('Verified: ' + ', '.join(installed))


if __name__ == '__main__':
    main()
