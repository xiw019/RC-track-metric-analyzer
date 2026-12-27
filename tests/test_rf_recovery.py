import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.core.rf_recovery import recover
from src.core.rf_recovery.gating import select


def sample(index, x, observed):
    return dict(frame=index, x=x, y=45, observed=observed, bbox=[x-8, 40, 16, 10],
                state="tracked" if observed else "predicted")


def detection(x):
    return dict(x=float(x), y=45., bbox=[float(x)-8, 40, 16, 10], score=.8)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.avi"
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (240, 200))
        try:
            for i in range(20):
                writer.write(np.full((200, 240, 3), i * 10, np.uint8))
        finally:
            writer.release()
        self.cancel = threading.Event()
        self.progress = Mock()
        self.rows = [sample(3, 20, True), sample(4, 24, True)]
        self.rows.extend(sample(i, 128, False) for i in range(5, 17))
        self.doc = dict(video=dict(frames=20, width=240, height=200),
                        cars=[dict(id=1, samples=self.rows)])
        loader = patch("src.core.rf_recovery.load_detector")
        self.load = loader.start()
        self.addCleanup(loader.stop)

    def run_recovery(self):
        return recover(self.path, self.doc, self.cancel, self.progress)

    def test_uses_measured_history_only_and_does_not_fill_long_gaps(self):
        def classify(frame, prior, gray, backgrounds):
            x, y, gap = prior
            self.assertEqual((x, y), (24 + gap * 4, 45))
            self.assertAlmostEqual(gray.mean(), (gap + 4) * 10, delta=2)
            self.assertAlmostEqual(backgrounds[0].mean(), 30, delta=2)
            return detection(x + 5) if gap > 1 else None
        self.load.return_value.side_effect = classify
        result = self.run_recovery()
        self.assertEqual(result["recovery"]["attempted"], 10)
        self.assertEqual(result["recovery"]["accepted"], 9)
        self.assertEqual(self.load.return_value.call_count, 10)
        self.assertEqual(self.progress.call_args.args[0], 1)
        for row in self.rows:
            self.assertEqual("recovery" in row, 6 <= row["frame"] <= 14)
            if row["frame"] >= 5:
                self.assertEqual((row["x"], row["observed"], row["state"]),
                                 (128, False, "predicted"))
        json.dumps(result, allow_nan=False)

    def test_two_searches_share_one_progress_bar(self):
        def search(*args):
            args[3](0, "Loading")
            args[3](1, "Looking for lost cars")
            return Mock(predict=None, __iter__=lambda found: iter(()), __len__=lambda found: 0)
        self.load.return_value.return_value = None
        with patch("src.core.rf_recovery.lost_runs", return_value=[1]), \
                patch("src.core.rf_recovery._long_gaps", side_effect=search):
            recover(self.path, self.doc, self.cancel, self.progress, confirm=True)
        seen = [call.args[0] for call in self.progress.call_args_list]
        self.assertEqual(seen, sorted(seen))
        self.assertEqual((seen[0], seen[1], seen[-1]), (0, .5, 1))

    def test_no_detection_for_measured_track(self):
        del self.rows[2:]
        self.rows[0]["recovery"] = detection(12)
        result = self.run_recovery()
        self.load.assert_not_called()
        self.assertEqual(result["recovery"]["attempted"], 0)
        self.assertNotIn("recovery", self.rows[0])

    def test_two_cars_cannot_claim_one_box_or_an_observed_car(self):
        del self.rows[5:]
        self.doc["cars"].append(dict(id=2, samples=[
            sample(4, 26, True), sample(5, 26, False), sample(6, 29, True), sample(7, 90, True)]))
        self.load.return_value.return_value = detection(28)
        result = self.run_recovery()
        self.assertEqual(result["recovery"]["attempted"], 4)
        self.assertEqual(result["recovery"]["accepted"], 1)
        self.assertEqual(self.rows[-1]["recovery"], detection(28))

    def test_cancel_and_error_leave_original_tracks_unchanged(self):
        original = json.dumps(self.doc)
        self.load.return_value.side_effect = [detection(23), RuntimeError("model error")]
        with self.assertRaisesRegex(RuntimeError, "model error"):
            self.run_recovery()
        self.assertEqual(json.dumps(self.doc), original)
        self.load.return_value.side_effect = None
        self.load.return_value.return_value = detection(23)
        def on_progress(fraction, message):
            if fraction > 0:
                self.cancel.set()
        self.progress.side_effect = on_progress
        self.run_recovery()
        self.assertTrue(self.cancel.is_set())
        self.assertEqual(json.dumps(self.doc), original)

    def test_rejects_static_and_low_confidence_detections(self):
        gray = np.zeros((200, 240), np.uint8)
        background = gray.copy()
        boxes = np.array([[40., 45., 16., 10.]])
        prior = (42, 45, 1)
        self.assertIsNone(select(boxes, np.array([.95]), prior, gray, [background]))
        gray[40:50, 32:48] = 255
        self.assertIsNone(select(boxes, np.array([.49]), prior, gray, [background]))
        self.assertEqual(select(boxes, np.array([.95]), prior, gray, [background]), 0)
