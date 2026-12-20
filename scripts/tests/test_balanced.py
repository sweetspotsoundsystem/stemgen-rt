"""Offline checks for native weight imports and the matched training source."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import stat
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


download = script('download-balanced-model')
training = script('verify-training-source')


def identity(data):
    return {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}


class ImportTest(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        root = Path(self.scratch.name)
        self.dest = root / 'models' / 'balanced'
        self.archive = root / 'native.zip'
        self.data = {'network.dat': b'network', 'head.dat': b'correction'}
        model = {'files': {name: identity(data) for name, data in self.data.items()}}
        self.data['manifest.json'] = json.dumps(model).encode()
        self.spec = {'model': model, 'manifest': identity(self.data['manifest.json'])['sha256']}
        change = patch.object(download, 'SPEC', self.spec)
        change.start()
        self.addCleanup(change.stop)
        self.pack()

    def pack(self, link=False):
        with zipfile.ZipFile(self.archive, 'w') as bundle:
            for key, data in self.data.items():
                entry = zipfile.ZipInfo(key)
                mode = stat.S_IFLNK if link and key == 'head.dat' else stat.S_IFREG
                entry.create_system = 3
                entry.external_attr = (mode | 0o644) << 16
                bundle.writestr(entry, data)
        self.spec['archive'] = identity(self.archive.read_bytes())

    def reject(self):
        with self.assertRaises(ValueError):
            download.install(self.dest, self.archive)
        self.assertFalse(self.dest.exists())
        self.assertFalse(list(self.dest.parent.glob('.balanced-*')))

    def test_import_then_verify_offline(self):
        download.install(self.dest, self.archive)
        self.archive.unlink()
        download.install(self.dest)
        self.assertEqual({p.name: p.read_bytes() for p in self.dest.iterdir()}, self.data)

    def test_existing_corrupt_directory_is_preserved(self):
        download.install(self.dest, self.archive)
        target = self.dest / 'head.dat'
        target.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            download.install(self.dest, self.archive)
        self.assertEqual(target.read_bytes(), b'changed')

    def test_corrupt_archive(self):
        self.archive.write_bytes(self.archive.read_bytes()[:-1] + b'X')
        self.reject()

    def test_incorrect_payload(self):
        self.data['network.dat'] = b'changed'
        self.pack()
        self.reject()

    def test_wrong_manifest(self):
        self.data['manifest.json'] = b'{}'
        self.pack()
        self.reject()

    def test_unexpected_member(self):
        self.data['../foreign'] = b'extra'
        self.pack()
        self.reject()
        self.assertFalse((self.dest.parent / 'foreign').exists())

    def test_link_member(self):
        self.pack(link=True)
        self.reject()


class SourceTest(unittest.TestCase):
    def test_matched_archive(self):
        self.assertEqual(training.verify(ROOT)['version'], '0.9.0')

    def test_no_header_or_fixture_drift(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for rel in ['balanced', 'model/training-source']:
                shutil.copytree(ROOT / rel, root / rel)
            for rel, message in [('runtime/fused_chain.h', 'header'),
                                 ('tests/fixtures/balanced-pytorch.bin', 'fixture'),
                                 ('model.json', 'model')]:
                target = root / 'balanced' / rel
                data = target.read_bytes()
                with self.subTest(rel=rel):
                    target.write_bytes(data + b' ')
                    with self.assertRaisesRegex(ValueError, message):
                        training.verify(root)
                    target.write_bytes(data)


if __name__ == '__main__':
    unittest.main()
