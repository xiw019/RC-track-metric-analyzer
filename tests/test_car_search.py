"""Checks for paused-frame proposals without loading model weights."""
import unittest
from unittest.mock import Mock

import numpy as np

from src.core.rf_recovery.search import LONG_EDGE, MAX_CROPS, MAX_SUGGESTIONS, reference_frames, search


def hit(x, y, score=.96):
    return dict(x=x, y=y, score=score, bbox=[x-9, y-6, 18, 12])


class PausedSearchTests(unittest.TestCase):
    def setUp(self):
        self.bg = np.zeros((360, 640), np.uint8)
        self.frame = np.zeros((*self.bg.shape, 3), np.uint8)
        self.frame[100:116, 220:242] = 220

    def test_needs_reference_and_foreground(self):
        detector = Mock()
        self.assertEqual(search(self.frame, [], detector), [])
        self.assertEqual(search(self.frame, [self.frame[:, :, 0]], detector), [])
        detector.assert_not_called()
        with self.assertRaises(ValueError):
            search(self.frame, [self.bg[:30]], detector)

    def test_parked_start_uses_reference_frames_after_launch(self):
        indices = reference_frames(120, 120, 900, 60)
        backgrounds = [self.frame[:, :, 0] if t < 220 else self.bg for t in indices]
        cars = search(self.frame, backgrounds, Mock(return_value=hit(231, 108)))
        self.assertEqual(len(cars), 1)
        for frame in (120, 121, 405, 899):
            refs = reference_frames(frame, 120, 900, 60)
            self.assertTrue(1 <= len(refs) <= 5)
            self.assertEqual(refs, sorted(set(refs)))
            self.assertTrue(all(120 <= t <= 900 and t != frame for t in refs))
        self.assertEqual(reference_frames(10, 10, 11, 60), [11])

    def test_no_detections_or_weak_detections_stay_empty(self):
        for guess in [None, hit(231, 108, .52), hit(231, 108, np.nan), hit(-1, 108)]:
            detector = Mock(return_value=guess)
            self.assertEqual(search(self.frame, [self.bg], detector), [])
            self.assertTrue(detector.called)

    def test_overlapping_crops_keep_best_and_pad_box(self):
        detector = Mock(side_effect=[hit(230, 108), hit(232, 109, .99)] + [None]*MAX_CROPS)
        selection, = search(self.frame, [self.bg], detector)
        self.assertEqual(selection["x"], 232)
        self.assertAlmostEqual(selection["score"], .99)
        self.assertGreater(selection["bbox"][2], 18)
        self.assertGreater(selection["bbox"][3], 12)
        for call in detector.call_args_list:
            frame, prior, gray, refs = call.args
            self.assertEqual(prior[2], 9)
            self.assertEqual(frame.shape[:2], gray.shape)
            self.assertEqual(gray.shape, refs[0].shape)

    def test_discovery_preserves_nearby_cars_and_removes_repeat_hits(self):
        detector = Mock(return_value=[hit(230, 108, .99), hit(260, 108, .97), hit(232, 108)])
        cars = search(self.frame, [self.bg], detector)
        self.assertEqual([car["x"] for car in cars], [230, 260])

    def test_more_candidates_than_tracking_slots_survive_filtering(self):
        detector = Mock(return_value=[hit(x, 108, .99 - x/10000) for x in range(50, 501, 50)])
        cars = search(self.frame, [self.bg], detector, allowed=lambda point: point[0] > 100)
        self.assertEqual([car["x"] for car in cars], list(range(150, 501, 50)))

    def test_a_track_without_limits_needs_a_higher_score(self):
        detector = Mock(return_value=[hit(230, 108, .97), hit(300, 108, .93), hit(400, 108, .89)])
        self.assertEqual([car["x"] for car in search(self.frame, [self.bg], detector)], [230])
        cars = search(self.frame, [self.bg], detector, allowed=lambda point: True)
        self.assertEqual([car["x"] for car in cars], [230, 300])

    def test_scale_back_clip_and_limit_work(self):
        frame = np.full((1440, 2560, 3), 240, np.uint8)
        guesses = [hit(2, 3, .999)] + [hit(x, 120) for x in range(50, 800, 68)]
        detector = Mock(side_effect=guesses + [None]*MAX_CROPS)
        boxes = search(frame, [np.zeros(frame.shape[:2], np.uint8)], detector)
        self.assertEqual(len(boxes), MAX_SUGGESTIONS)
        self.assertEqual(boxes[0]["bbox"][:2], [0, 0])
        self.assertEqual((boxes[1]["x"], boxes[1]["y"]), (100, 240))
        self.assertLessEqual(detector.call_count, MAX_CROPS)
        for call in detector.call_args_list:
            self.assertLessEqual(max(call.args[0].shape[:2]), LONG_EDGE)
        for box in boxes:
            x, y, w, h = box["bbox"]
            self.assertTrue(0 <= x < x+w <= 2560)
            self.assertTrue(0 <= y < y+h <= 1440)


if __name__ == "__main__":
    unittest.main()
