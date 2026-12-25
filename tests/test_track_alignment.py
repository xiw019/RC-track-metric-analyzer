import unittest
from pathlib import Path
import tempfile
from threading import Event

import cv2
import numpy as np

from src.core.track_alignment import align_frames


class TrackAlignmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "moving.avi"
        self.points = [[300, 160], [440, 165], [455, 235], [290, 225]]
        h, w = 360, 960
        scene = np.full((h, w, 3), 58, np.uint8)
        rng = np.random.default_rng(42)
        for x, y in rng.integers((30, 50), (w-30, h-25), size=(250, 2)):
            cv2.rectangle(scene, (x-3, y-3), (x+4, y+4), (207, 213, 199), -1)
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (w, h))
        self.assertTrue(writer.isOpened())
        self.transforms = []
        try:
            for i in range(10):
                transform = np.eye(3)
                transform[:2] = cv2.getRotationMatrix2D((w/2, h/2), .1*i, 1 + .001*i)
                transform[:2, 2] += (1.5*i, .7*i)
                self.transforms.append(transform)
                image = cv2.warpPerspective(scene, transform, (w, h))
                cv2.rectangle(image, (50+70*i, 125), (95+70*i, 155), (255, 255, 255), -1)
                writer.write(image)
            writer.write(np.zeros_like(scene))
        finally:
            writer.release()

    def test_frame_to_reference_direction_and_missing_frame(self):
        reference = 4
        transforms, valid = align_frames(self.path, reference, self.points)
        self.assertEqual(transforms.shape, (11, 3, 3))
        self.assertTrue(valid[:10].all())
        self.assertFalse(valid[-1])
        np.testing.assert_array_equal(transforms[reference], np.eye(3))
        np.testing.assert_array_equal(transforms[-1], np.eye(3))
        probes = np.float64([[[100, 130], [840, 265], [560, 185]]])
        expected = cv2.perspectiveTransform(probes, self.transforms[reference])
        for i in range(10):
            aligned = cv2.perspectiveTransform(probes, transforms[i] @ self.transforms[i])
            np.testing.assert_allclose(aligned, expected, atol=.5)

    def test_invalid_and_untextured_references(self):
        with self.assertRaises(ValueError):
            align_frames(self.path, 11, self.points)
        _, valid = align_frames(self.path, 10, [])
        self.assertEqual(int(valid.sum()), 1)
        self.assertTrue(valid[10])

    def test_subrange_uses_absolute_indices_and_separate_references(self):
        for ref in (0, 3, 4, 5, 9):
            with self.subTest(reference=ref):
                matrices, valid = align_frames(self.path, ref, self.points, frame_range=(4,6), finish_frame=8)
                self.assertEqual(set(np.flatnonzero(valid)), {ref,4,5,6,8})
                for index in (4,5,6,8):
                    actual = matrices[index] @ self.transforms[index]
                    np.testing.assert_allclose(actual[:2,2], self.transforms[ref][:2,2], atol=.5)
        with self.assertRaises(ValueError):
            align_frames(self.path, 4, self.points, frame_range=(5,4))

    def test_progress_covers_the_selected_range(self):
        seen = []
        align_frames(self.path, 0, self.points, frame_range=(2, 5), progress=seen.append)
        self.assertEqual(seen, [0, .25, .5, .75])

    def test_cancellation(self):
        event = Event()
        event.set()
        with self.assertRaises(InterruptedError):
            align_frames(self.path, 0, self.points, event)
