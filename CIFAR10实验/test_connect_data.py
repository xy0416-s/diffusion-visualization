import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import connect_data


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "external.tar.gz"
        self.source.write_bytes(b"fixture")
        self.target = Path(tmp.name) / "data" / "cifar-10-binary.tar.gz"
        checksum = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.enterContext(patch.object(connect_data, "SHA256", checksum))

    def test_check_and_repeated_connection(self):
        connect_data.connect(self.source, self.target, check_only=True)
        self.assertFalse(self.target.parent.exists())
        connect_data.connect(self.source, self.target)
        connect_data.connect(self.source, self.target)
        self.assertTrue(self.target.is_symlink())
        self.assertTrue(self.target.samefile(self.source))

    def test_no_link_for_bad_or_missing_data(self):
        self.source.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            connect_data.connect(self.source, self.target)
        with self.assertRaises(FileNotFoundError):
            connect_data.connect(self.target, self.target)
        self.assertFalse(self.target.is_symlink())

    def test_model_uses_its_own_digest_and_ignores_dataset_variable(self):
        model = self.source.with_name("external.pt")
        model.write_bytes(b"model")
        target = self.target.with_name("model.pt")
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        self.enterContext(patch.dict(connect_data.MODELS, {"ddpm": (target, digest)}))
        self.enterContext(patch.dict(os.environ, {"CIFAR10_ARCHIVE": str(self.source)}))
        self.enterContext(patch("builtins.print"))
        with patch("sys.argv", ["connect_data.py", "--model", "ddpm", str(model)]):
            connect_data.main()
        self.assertTrue(target.is_symlink())
        self.assertTrue(target.samefile(model))
        with patch("sys.argv", ["connect_data.py", "--model", "ddpm", "--check"]):
            connect_data.main()
        with self.assertRaisesRegex(ValueError, "模型权重校验失败"):
            connect_data.connect(self.source, target, model_sha256=digest)
        self.assertFalse(self.target.exists())

    def test_never_replace_a_file_or_broken_link(self):
        self.target.parent.mkdir()
        self.target.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            connect_data.connect(self.source, self.target)
        self.assertEqual(self.target.read_bytes(), b"existing")
        self.target.unlink()
        self.target.symlink_to("missing")
        with self.assertRaises(FileExistsError):
            connect_data.connect(self.source, self.target)
        self.assertEqual(self.target.readlink(), Path("missing"))
