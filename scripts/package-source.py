#!/usr/bin/env python3
"""Archive the exact plugin and pinned JUCE sources alongside binary artifacts."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
JUCE_COMMIT = 'c352e2489000ffeb9e397051377d75eef2efe641'
LEGACY_WEIGHTS = {'model/model.onnx', 'model/parallel/bass.onnx',
                  'model/parallel/drums.onnx', 'model/parallel/vocals.onnx'}


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def blobs(root, revision):
    """Read committed bytes, bypassing platform line endings and LFS filters."""
    tree = git(root, 'ls-tree', '-rz', revision)
    command = ['git', '-C', str(root), 'cat-file', '--batch']
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for item in tree.split(b'\0'):
            if not item:
                continue
            meta, raw = item.split(b'\t', 1)
            name = raw.decode()
            mode, kind, oid = meta.split()
            if root == ROOT and name in LEGACY_WEIGHTS:
                continue
            if kind != b'blob' or mode not in (b'100644', b'100755'):
                raise ValueError('Unexpected source type: ' + name)
            if root == ROOT and name.endswith(('.onnx', '.dat', '.pt', '.m4a', '.flac')):
                raise ValueError('Model/data payload in source: ' + name)
            proc.stdin.write(oid + b'\n')
            proc.stdin.flush()
            actual, kind, size = proc.stdout.readline().split()
            if actual != oid or kind != b'blob':
                raise ValueError('Mismatched source: ' + name)
            data = proc.stdout.read(int(size))
            if len(data) != int(size) or proc.stdout.read(1) != b'\n':
                raise ValueError('Truncated source: ' + name)
            if data.startswith(b'version https://git-lfs.github.com/spec/'):
                raise ValueError('Unexpected LFS pointer: ' + name)
            yield name, int(mode[-3:], 8), data
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Could not read source objects')


def add(archive, name, data, mode=0o644):
    info = tarfile.TarInfo(name)
    info.mode = mode
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def verify_extracted(folder):
    receipt = json.loads((folder / 'source-identity.json').read_bytes())
    if receipt['juce_commit'] != JUCE_COMMIT:
        raise ValueError('Unexpected JUCE source')
    required = {'JUCE/CMakeLists.txt', 'stemgenrt/CMakeLists.txt', 'stemgenrt/balanced/model.json',
                'stemgenrt/scripts/qualify-macos.sh', 'stemgenrt/model/training-source/sha256.json'}
    if not required.issubset(receipt['sha256']):
        raise ValueError('Missing source records')
    for name, expected in receipt['sha256'].items():
        path = folder / name
        if (name.split('/')[0] not in ('stemgenrt', 'JUCE') or path.resolve() != path.absolute()
                or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
            raise ValueError('Changed source: ' + name)
    print(json.dumps({'plugin_commit': receipt['plugin_commit'], 'juce_commit': JUCE_COMMIT,
                      'verified': len(receipt['sha256'])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-extracted', action='store_true',
                        help='Compare extracted sources against the included identity file')
    parser.add_argument('--juce-source', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.verify_extracted:
        if args.juce_source or args.output:
            parser.error('Verification does not create an archive')
        verify_extracted(ROOT.parent)
        return
    if not args.juce_source or not args.output:
        parser.error('Provide both --juce-source and --output')
    if args.output.exists() or args.output.is_symlink():
        parser.error('Use a new archive path')
    if git(args.juce_source, 'rev-parse', 'HEAD').decode().strip() != JUCE_COMMIT:
        parser.error('JUCE checkout is not the pinned 8.0.11 source')
    receipt = {'plugin_commit': git(ROOT, 'rev-parse', 'HEAD').decode().strip(),
               'juce_commit': JUCE_COMMIT, 'sha256': {}}
    for root in (ROOT, args.juce_source):
        if git(root, 'status', '--porcelain', '--untracked-files=no').strip():
            parser.error('Archive committed source only: ' + str(root))
    with (args.output.open('xb') as raw,
          gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as zipped,
          tarfile.open(fileobj=zipped, mode='w|') as archive):
        for prefix, root, revision in [('stemgenrt', ROOT, receipt['plugin_commit']),
                                       ('JUCE', args.juce_source, JUCE_COMMIT)]:
            for name, mode, data in blobs(root, revision):
                key = prefix + '/' + name
                receipt['sha256'][key] = hashlib.sha256(data).hexdigest()
                add(archive, key, data, mode)
        data = (json.dumps(receipt, indent=2) + '\n').encode()
        add(archive, 'source-identity.json', data)
    print(json.dumps({'archive': args.output.name,
                      'sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      'files': len(receipt['sha256'])}))


if __name__ == '__main__':
    main()
