import tempfile
import unittest
from pathlib import Path

from src.core.calibration_store import calibration_path, video_fingerprint


class CalibrationStoreTests(unittest.TestCase):
    def test_same_content_has_stable_identity_across_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.mov"
            second = root / "renamed.mov"
            payload = b"video-content" * 20000
            first.write_bytes(payload)
            second.write_bytes(payload)
            self.assertEqual(video_fingerprint(first), video_fingerprint(second))

    def test_different_recordings_get_different_calibration_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "clip.mov"
            second = root / "clip-copy.mov"
            first.write_bytes(b"recording-one")
            second.write_bytes(b"recording-two")
            first_path = calibration_path(root / "exports", first)
            second_path = calibration_path(root / "exports", second)
            self.assertNotEqual(first_path, second_path)
            self.assertEqual(first_path.parent.name, "calibrations")


if __name__ == "__main__":
    unittest.main()
