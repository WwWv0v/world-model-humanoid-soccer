"""Regression checks for untrusted archive boundaries and non-destructive installs."""
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from .release_assets import install, sha256


class TestAssetInstall(unittest.TestCase):
    def package(self, folder, extra=None):
        archive = folder / 'models.tar.gz'
        with tarfile.open(archive, 'w:gz') as target:
            item = tarfile.TarInfo('checkpoints/model.pth')
            item.size = 4
            target.addfile(item, io.BytesIO(b'data'))
            if extra is not None:
                target.addfile(extra, io.BytesIO(b''))
        manifest = {'archive': {'sha256': sha256(archive)}, 'models': [{
            'path': 'checkpoints/model.pth', 'bytes': 4,
            'sha256': hashlib.sha256(b'data').hexdigest()}]}
        return archive, manifest

    def test_checksum_failure_does_not_install(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, manifest = self.package(root)
            manifest['archive']['sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'Archive SHA256'):
                install(archive, manifest, root / 'dest')
            self.assertFalse((root / 'dest').exists())

    def test_traversal_and_symlink_are_rejected_before_install(self):
        for name, kind in [('../escape', tarfile.REGTYPE), ('checkpoints/link', tarfile.SYMTYPE)]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                member = tarfile.TarInfo(name)
                member.type = kind
                member.linkname = '/tmp/outside'
                archive, manifest = self.package(root, member)
                with self.assertRaisesRegex(ValueError, 'Unsafe archive'):
                    install(archive, manifest, root / 'dest')
                self.assertFalse((root / 'dest').exists())

    def test_valid_install_is_idempotent_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, manifest = self.package(root)
            dest = root / 'dest'
            install(archive, manifest, dest)
            install(archive, manifest, dest)
            target = dest / 'checkpoints/model.pth'
            target.write_bytes(b'user checkpoint')
            with self.assertRaisesRegex(ValueError, 'Refusing to overwrite'):
                install(archive, manifest, dest)
            self.assertEqual(target.read_bytes(), b'user checkpoint')


if __name__ == '__main__':
    unittest.main()
