import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.core import lens_calibration as lens


SIZE = (720, 480)
K = np.array([[510., 0., 358.], [0., 508., 242.], [0., 0., 1.]])
D = np.array([-0.16, 0.052, 0.002, -0.001, 0.0])


def board_frame(i):
    """Render a board with known distortion, including its white margin."""
    x, y = (0.22, 0.5, 0.78)[i % 3], (0.24, 0.5, 0.76)[i // 3 % 3]
    depth = 19 + i % 4
    t = np.array([(x - 0.5) * SIZE[0] / K[0, 0], (y - 0.5) * SIZE[1] / K[1, 1], 1.]) * depth
    r = np.array([0.38 * np.sin(2 * i), 0.35 * np.cos(i), 0.19 * np.sin(i)])
    scale = 3
    canvas = np.full((SIZE[1] * scale, SIZE[0] * scale), 255, np.uint8)
    for row in range(7):
        for col in range(row % 2, 10, 2):
            points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
            points += (col - 5, row - 3.5, 0)
            corners = cv2.projectPoints(points, r, t, K, D)[0]
            cv2.fillConvexPoly(canvas, np.rint(corners * scale).astype(np.int32), 0)
    return cv2.resize(canvas, SIZE, interpolation=cv2.INTER_AREA)


def projected_views(tilt=0.36, move=1):
    board = np.zeros((54, 3), dtype=np.float32)
    board[:, :2] = np.indices((9, 6)).T.reshape(-1, 2) - (4, 2.5)
    views = []
    for i in range(18):
        r = np.array([tilt * np.sin(i), tilt * np.cos(i), 0.2 * np.sin(0.8 * i)])
        t = np.array([(i % 3 - 1) * 8 * move, (i // 3 % 3 - 1) * 5 * move, 20 + i % 4], float)
        views.append(cv2.projectPoints(board, r, t, K, D)[0].reshape(-1, 2))
    return views


class LensCalibrationTests(unittest.TestCase):
    def video(self, frames):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "board.avi"
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, SIZE, False)
        self.assertTrue(out.isOpened())
        try:
            for frame in frames:
                out.write(frame)
        finally:
            out.release()
        return path

    def test_known_lens_end_to_end(self):
        path = self.video(board_frame(i) for i in range(18))
        result = lens.calibrate_video(path, *SIZE)
        json.dumps(result, allow_nan=False)
        self.assertEqual((result["width"], result["height"]), SIZE)
        self.assertGreaterEqual(result["views"], 10)
        self.assertLess(result["rms"], 0.4)
        np.testing.assert_allclose(result["K"], K, atol=8)
        np.testing.assert_allclose(result["D"][:2], D[:2], atol=0.025)
        np.testing.assert_allclose(result["D"][2:], D[2:], atol=0.004)

    def test_mismatched_recording_rejected(self):
        with self.assertRaisesRegex(ValueError, "720×480.*1920×1080"):
            lens.calibrate_video(self.video([board_frame(0)]), 1920, 1080)

    def test_rejects_insufficient_coverage(self):
        with self.assertRaisesRegex(ValueError, "covered too little"):
            lens._fit(projected_views(move=0.15), SIZE)

    def test_rejects_constant_board_normal(self):
        with self.assertRaisesRegex(ValueError, "angle varied too little"):
            lens._fit(projected_views(tilt=0), SIZE)

    def test_one_bad_view_is_removed_before_refitting(self):
        views = projected_views()
        views[3] += np.random.default_rng(123).normal(0, 6, views[3].shape)
        result = lens._fit(views, SIZE)
        self.assertEqual(result["views"], len(views) - 1)
        np.testing.assert_allclose(result["K"], K, atol=0.01)

    def test_identical_views_are_not_counted(self):
        frame = cv2.cvtColor(board_frame(4), cv2.COLOR_GRAY2BGR)
        points = lens._corners(frame)
        self.assertIsNotNone(points)
        with self.assertRaisesRegex(ValueError, "distinct checkerboard views"):
            lens._diverse_views([points, points[::-1]] * 9, SIZE)

    def test_unreadable_file(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "Could not open"):
            lens.calibrate_video(Path(folder) / "missing.mp4", *SIZE)

    def test_invalid_movie_has_bounded_work(self):
        with patch.object(cv2, "VideoCapture") as capture, patch.object(lens, "_corners", return_value=None) as detect:
            cap = capture.return_value
            cap.get.return_value = 10**9
            cap.retrieve.return_value = True, np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
            with self.assertRaisesRegex(ValueError, "Detected 0 .* clear checkerboard frames"):
                lens.calibrate_video("long.mov", *SIZE)
            self.assertLessEqual(cap.grab.call_count, lens._MAX_FRAMES)
            self.assertLessEqual(detect.call_count, lens._MAX_SAMPLES)
            cap.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
