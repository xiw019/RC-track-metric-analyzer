import unittest

import cv2
import numpy as np

from src.core.seam_detection import detect_seams


class SeamDetectionTests(unittest.TestCase):
    corners = np.float32([[100, 100], [460, 100], [460, 340], [100, 340]])

    def floor(self, columns=True, rows=True):
        frame = np.full((440, 620, 3), 60, np.uint8)
        if columns:
            for x in range(40, 620, 60):
                cv2.line(frame, (x, 0), (x, 439), (50, 50, 50), 2)
        if rows:
            for y in range(40, 440, 60):
                cv2.line(frame, (0, y), (619, y), (50, 50, 50), 2)
        return frame

    def test_oblique_grid_refines_approximate_seeds(self):
        frame = self.floor()
        matrix = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [619, 0], [619, 439], [0, 439]]),
            np.float32([[100, 20], [630, 61], [710, 490], [21, 455]]))
        view = cv2.warpPerspective(frame, matrix, (740, 520))
        corners = cv2.perspectiveTransform(self.corners[:, None, :], matrix)[:, 0]
        seeds = corners + np.float32([[2, -3], [-2, 1], [2, 2], [-1, -2]])
        points = detect_seams(view, seeds, 6, 4)
        self.assertGreaterEqual(len(points), 18)
        self.assertLessEqual(len(points), 60)
        indices = {(x, y) for _, _, x, y in points}
        self.assertEqual(len(indices), len(points))
        self.assertFalse(indices.intersection({(0, 0), (6, 0), (6, 4), (0, 4)}))
        self.assertTrue(any(x < 0 or y < 0 for x, y in indices))
        marks = np.float64(points)
        actual = cv2.perspectiveTransform(marks[:, None, :2].copy(), np.linalg.inv(matrix))[:, 0]
        np.testing.assert_allclose(actual, 100 + 60*marks[:, 2:], atol=1.2)

    def test_no_intersections_on_blank_or_one_direction(self):
        for x, y in ((False, False), (True, False), (False, True)):
            with self.subTest(columns=x, rows=y):
                self.assertEqual(detect_seams(self.floor(x, y), self.corners, 6, 4), [])

    def test_never_invents_a_hidden_crossing(self):
        frame = self.floor()
        cv2.rectangle(frame, (180, 130), (320, 250), (60, 60, 60), -1)
        points = detect_seams(frame, self.corners, 6, 4)
        self.assertGreater(len(points), 10)
        self.assertNotIn((3, 2), {(x, y) for _, _, x, y in points})

    def test_invalid_seed_rectangle_returns_no_candidates(self):
        frame = self.floor()
        for seeds in (self.corners[[0, 3, 1, 2]], self.corners-150, self.corners[:3]):
            self.assertEqual(detect_seams(frame, seeds, 6, 4), [])
        self.assertEqual(detect_seams(frame, self.corners, 0, 4), [])
        self.assertEqual(detect_seams(frame, self.corners, 1000000, 4), [])
