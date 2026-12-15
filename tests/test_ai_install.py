"""Exercise the AI pack layout without requiring a CUDA installation."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

from apps.windows.package_ai import archive


class AiPackageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "ai"
        self.folder.mkdir()
        self.zip = self.folder.parent / "gpu.zip"

    def test_explicit_members_only_under_private_root(self):
        files = [Path("torch/lib/torch.dll"), Path("models/rf-detr-small/model.safetensors")]
        for rel in files:
            (self.folder / rel).parent.mkdir(parents=True)
            (self.folder / rel).write_bytes(b"payload")
        (self.folder / "stale.data").write_bytes(b"ignored")
        with contextlib.redirect_stdout(io.StringIO()):
            archive(self.folder, files, self.zip)
        with zipfile.ZipFile(self.zip) as z:
            self.assertEqual(z.namelist(), ["ai/" + p.as_posix() for p in files])
            for name in z.namelist():
                self.assertEqual(z.read(name), b"payload")

    def test_unsafe_or_overlong_windows_paths(self):
        for files in ([Path("../other")], [self.folder / "absolute"],
                      [Path("Torch.dll"), Path("torch.dll")], [Path("x" * 150)]):
            with self.subTest(files=files), self.assertRaises(ValueError):
                archive(self.folder, files, self.zip)
        self.assertFalse(self.zip.exists())

    def test_output_cannot_overwrite_its_input(self):
        file = self.folder / "source.dll"
        file.write_bytes(b"safe")
        with self.assertRaises(ValueError):
            archive(self.folder, [Path(file.name)], file)
        self.assertEqual(file.read_bytes(), b"safe")
