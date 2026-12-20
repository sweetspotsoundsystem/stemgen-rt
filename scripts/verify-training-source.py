#!/usr/bin/env python3
"""Check the bundled complete training source against the plugin version."""
import hashlib
import json
from pathlib import Path
import re
import tarfile


def verify(root):
    root = Path(root)
    version = re.search(r'project\(AudioPlugin VERSION (\d+\.\d+\.\d+)\)',
                        (root / 'balanced/CMakeLists.txt').read_text()).group(1)
    folder = root / 'model/training-source'
    manifest = json.loads((folder / 'sha256.json').read_text())
    filename = f'stemgenrt-{version}.tar.gz'
    if manifest.get('release') != 'v' + version:
        raise ValueError('Training source version differs from the plugin')
    for key in ('public_source_commit', 'public_source_tree'):
        if not re.fullmatch(r'[0-9a-f]{40}', manifest.get(key, '')):
            raise ValueError('Training source needs an exact public commit and tree')
    if manifest.get('public_source_repository') != 'https://github.com/sweetspotsoundsystem/StemgenRT-5.8':
        raise ValueError('Training source repository differs')
    archive = folder / filename
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest.get(filename):
        raise ValueError('Training source archive checksum differs')
    prefix = f'stemgenrt-{version}/'
    with tarfile.open(archive) as stream:
        files = {}
        for member in stream.getmembers():
            if member.isdir():
                continue
            if not member.isfile() or not member.name.startswith(prefix):
                raise ValueError('Training source archive has an unexpected member')
            name = member.name[len(prefix):]
            if (not name or '\\' in name or Path(name).is_absolute() or '..' in Path(name).parts or name in files
                    or {'paper', 'papers', 'research', 'runs', 'datasets'}.intersection(Path(name).parts)
                    or name.endswith(('.pt', '.onnx', '.dat', '.m4a', '.flac', '.wav'))):
                raise ValueError('Training source archive contains an excluded or duplicate member')
            files[name] = stream.extractfile(member).read()
    required = {
        'stemgenrt/' + name + '.py' for name in (
            'independent', 'banded', 'specialist', 'trainer', 'losses', 'data',
            'checkpoint', 'recovery', 'evaluation', 'independent_export', 'partition_independent',
            'stem_balance', 'stem_balance_training', 'stem_balance_evaluation', 'stem_balance_export',
            'stem_assignment', 'stem_assignment_training', 'stem_assignment_evaluation',
            'stem_blends', 'stem_blends_objective', 'stem_blends_data', 'stem_blends_training',
            'stem_response_training', 'stem_attention_remix', 'ni_stem_crops',
            'fused_specialists', 'streaming')}
    required.update({'stemgenrt/balanced_native.json', 'stemgenrt/streaming_models.json',
                     'scripts/build_balanced_fixture.py', 'scripts/package_balanced_native.py',
                     'docs/balanced.md', 'tests/test_stem_balance_training.py',
                     'tests/test_stem_balance_evaluation.py', 'tests/test_stem_balance.py',
                     'tests/fixtures/balanced-pytorch.bin', 'tests/fixtures/balanced-pytorch.json',
                     'tests/fused_chain_probe.cpp', 'WEIGHTS-LICENSE.md'})
    required.update({'configs/vocals-independent.json', 'configs/bass-specialist.json',
                     'configs/drums-specialist.json', 'scripts/export_independent_model.py',
                     'train_streaming.py', 'docs/training.md', 'docs/independent-stems.md',
                     'tests/test_partition_independent.py', 'LICENSE', 'PKG-INFO'})
    if not required.issubset(files):
        raise ValueError('Matching model/training/export support is incomplete: '
                         + ', '.join(sorted(required - files.keys())))
    if f'Version: {version}' not in files['PKG-INFO'].decode().splitlines():
        raise ValueError('Packaged Python version differs from the plugin')
    check_runtime(root / 'balanced', files, manifest['release'])
    return {'version': version, 'archive': filename, 'files': len(files),
            'public_source_commit': manifest['public_source_commit']}


def check_runtime(folder, files, release):
    identity = (folder / 'model.json').read_bytes()
    spec = json.loads(identity)
    if (identity != files['stemgenrt/balanced_native.json'] or spec['release'] != release
            or spec['arm'] != 'balance' or spec['name'] != 'dj-stem-balance'):
        raise ValueError('Native model differs from training source')
    headers = sorted((folder / 'runtime').glob('*.h'))
    if [p.name for p in headers] != sorted(spec['headers']) or 'fused_chain.h' not in spec['headers']:
        raise ValueError('Incomplete native runtime')
    for path in headers:
        data = path.read_bytes()
        if (data != files['stemgenrt/' + path.name]
                or hashlib.sha256(data).hexdigest() != spec['headers'][path.name]):
            raise ValueError('Runtime header differs from training source: ' + path.name)
    current = json.loads(files['stemgenrt/streaming_models.json'])['current']
    contract = spec['model']['contract']
    expected = {'tracks': 1, 'input_channels': 2, 'rate': 44100, 'frames': 128, 'alignment': 127,
                'delay': 255, 'extra_lookahead': 0, 'graph_states': 15, 'state_values': 30688,
                'stem_order': ['drums', 'bass', 'vocals', 'other']}
    if (any(contract[k] != v for k, v in expected.items())
            or current['release'] != release or current['sha256'] != spec['onnx']
            or len(current['states']) != contract['graph_states']
            or current['graph_alignment_samples'] != contract['alignment']
            or current['algorithmic_latency_samples'] != contract['delay']):
        raise ValueError('Inconsistent streaming contract')
    # Separate fixtures exercise the native host and arbitrary-length ONNX API.
    ref = json.loads(files['tests/fixtures/balanced-pytorch.json'])
    if (ref['deployment_graph_sha256'] != spec['onnx'] or ref['plan_sha256'] != spec['plan']
            or ref['endpoint_sha256'] != spec['endpoint'] or ref['sources'] != contract['stem_order']
            or ref['model_state_sha256'] != current['model_state_sha256']
            or ref['fixture_sha256'] != hashlib.sha256(files['tests/fixtures/balanced-pytorch.bin']).hexdigest()):
        raise ValueError('ONNX fixture differs from selected run')
    fixture = folder / 'tests/fixtures/balanced-pytorch.json'
    info = json.loads(fixture.read_bytes())
    if (any(info[key] != spec[key] for key in ('checkpoint', 'manifest', 'source'))
            or info['order'] != contract['stem_order']
            or info['sha256'] != hashlib.sha256(fixture.with_suffix('.bin').read_bytes()).hexdigest()):
        raise ValueError('Native fixture differs from selected run')


if __name__ == '__main__':
    print(json.dumps(verify(Path(__file__).resolve().parents[1]), indent=2))
