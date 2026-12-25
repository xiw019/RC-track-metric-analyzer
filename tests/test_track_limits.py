"""Synthetic overhead recordings exercise RCP detection without private video."""
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from src.core.track_limits import detect_limits


class TrackLimitsTests(unittest.TestCase):
    def setUp(self):
        # The calibration marks describe only part of the mat.
        self.plane = SimpleNamespace(
            matrix=np.array([[.01, 0, -3], [0, .01, -2], [0, 0, 1]]),
            corners=np.float64([[0, 0], [3, 0], [3, 2], [0, 2]]), lens=None)
        self.frame = np.full((650, 900, 3), 232, np.uint8)
        cv2.rectangle(self.frame, (100, 150), (800, 550), (70, 65, 65), -1)
        cv2.line(self.frame, (310, 280), (640, 280), (225, 225, 225), 12)
        cv2.line(self.frame, (510, 400), (510, 550), (220, 220, 220), 11)
        cv2.rectangle(self.frame, (160, 10), (770, 90), (52, 53, 53), -1)
        cv2.rectangle(self.frame, (365, 38), (390, 53), (240, 240, 240), -1)

    def test_partial_calibration_and_reflection(self):
        for color in [(50, 40, 200), (136, 82, 184)]:
            with self.subTest(rail=color):
                cv2.line(self.frame, (100, 150), (190, 150), color, 11)
                cv2.line(self.frame, (580, 280), (640, 280), color, 11)
                mask = detect_limits(self.frame, self.plane)
                self.assertIsNotNone(mask)
                ring = np.float32(mask.outer)
                for point in [(-1.8, -.3), (4.8, 3.3), (0, 0), (3.9, .1)]:
                    self.assertGreaterEqual(cv2.pointPolygonTest(ring, point, False), 0)
                for point in [(.78, -1.55), (5.7, 1)]:
                    self.assertLess(cv2.pointPolygonTest(ring, point, False), 0)
                self.assertEqual(mask.holes, [])

    def rails(self):
        for a, b in (((100, 150), (190, 150)), ((580, 280), (640, 280))):
            cv2.line(self.frame, a, b, (50, 40, 200), 11)

    def test_a_far_lane_under_glare_belongs_to_the_track(self):
        self.rails()
        cv2.rectangle(self.frame, (100, 158), (800, 198), (160, 158, 158), -1)
        ring = np.float32(detect_limits(self.frame, self.plane).outer)
        for point in [(-1.8, -.3), (3, -.35), (4.8, 3.3)]:
            self.assertGreaterEqual(cv2.pointPolygonTest(ring, point, False), 0)

    def test_a_grey_floor_beside_the_mat_stays_outside(self):
        self.rails()
        mat = (self.frame[..., 1] != 232)
        self.frame[~mat] = 165
        ring = np.float32(detect_limits(self.frame, self.plane).outer)
        self.assertGreaterEqual(cv2.pointPolygonTest(ring, (4.8, 3.3), False), 0)
        for point in [(5.7, 1), (0, 4.2), (-2.7, 1)]:
            self.assertLess(cv2.pointPolygonTest(ring, point, False), 0)

    def test_insufficient_evidence_leaves_tracking_unrestricted(self):
        self.assertIsNone(detect_limits(self.frame, self.plane))
        self.assertIsNone(detect_limits(np.zeros_like(self.frame), self.plane))
        self.frame[:] = (60, 65, 70)
        cv2.rectangle(self.frame, (150, 240), (180, 260), (60, 60, 215), -1)
        self.assertIsNone(detect_limits(self.frame, self.plane))
