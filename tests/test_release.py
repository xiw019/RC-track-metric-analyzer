"""Both platform builds share one version, one engine and one user guide."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps"))
import common  # noqa: E402


class ReleaseTests(unittest.TestCase):
    def test_hard_coded_versions_match_the_version_file(self):
        common.check_versions()
        self.assertRegex(common.version(), r"^\d+\.\d+\.\d+$")

    def test_each_platform_guide_has_the_shared_steps_and_its_own_notes(self):
        notes = {"windows": ("NVIDIA", "%LOCALAPPDATA%"), "macos": ("Apple", "~/Library")}
        steps = (ROOT / "apps/guide/steps.txt").read_text(encoding="utf8").split("@DEVICE@")[0]
        for platform, (device, library) in notes.items():
            with self.subTest(platform=platform):
                text = common.guide(platform)
                self.assertIn(common.version(), text.splitlines()[0])
                self.assertIn(steps, text)
                self.assertIn(device, text)
                self.assertIn(library, text)
                self.assertNotRegex(text, r"@[A-Z]+@")
        self.assertNotIn("NVIDIA", common.guide("macos"))


if __name__ == "__main__":
    unittest.main()
