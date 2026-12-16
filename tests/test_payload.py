"""Exercise the Windows payload cache with small synthetic files."""
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from apps.windows.payload import matches, write_payload


class PayloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "base.zip"
        self.out = self.root / "release.zip"
        self.runtime = self.root / "python/python.exe"
        self.app = self.root / "app/entry.py"
        for p in (self.runtime, self.app):
            p.parent.mkdir()
            p.write_bytes(b"original")

    def build(self):
        write_payload(self.root, [self.app, self.runtime], self.out, self.cache)
        with ZipFile(self.out) as archive:
            self.assertCountEqual(archive.namelist(), ["python/python.exe", "app/entry.py"])
            self.assertEqual(archive.read("python/python.exe"), self.runtime.read_bytes())
            self.assertEqual(archive.read("app/entry.py"), self.app.read_bytes())

    def test_fresh_app_and_same_size_runtime_change(self):
        self.build()
        identity = {"python/python.exe": self.runtime}
        self.app.write_bytes(b"new code")
        self.assertTrue(matches(self.cache, identity))
        self.build()
        self.runtime.write_bytes(b"modified")
        self.assertFalse(matches(self.cache, identity))
        self.build()

    def test_stale_members_and_damaged_archive(self):
        self.build()
        with ZipFile(self.cache, "a") as archive:
            archive.writestr("extra", b"unrelated")
        self.build()
        self.cache.write_bytes(b"broken")
        self.build()

    def test_reject_private_files_and_duplicates_before_reuse(self):
        self.build()
        for path in (self.root / "user.mp4", self.app):
            with self.assertRaises(RuntimeError):
                write_payload(self.root, [self.app, path], self.out, self.cache)
