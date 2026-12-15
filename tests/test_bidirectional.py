import copy
import json
import math
from pathlib import Path
import tempfile
from threading import Event
import unittest

import cv2
import numpy as np

from src.core.bidirectional import refine


class BidirectionalTests(unittest.TestCase):
    @staticmethod
    def center(i):
        return 35+13*i, 50+round(10*math.sin(math.pi*i/10))

    def clip(self, hidden=()):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.video = Path(tmp.name)/"curved.avi"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"),
                                 30, (220, 140))
        self.assertTrue(writer.isOpened())
        rows = []
        try:
            for i in range(11):
                image = np.full((140, 220, 3), 55, np.uint8)
                x, y = self.center(i)
                if i not in hidden:
                    cv2.rectangle(image, (x-13, y-8), (x+13, y+8), (220, 195, 210), -1)
                    cv2.rectangle(image, (x-8, y-4), (x-2, y+4), (28, 56, 90), -1)
                    cv2.circle(image, (x+4, y), 3, (25, 25, 25), -1)
                writer.write(image)
                seen = i in (0, 1, 9, 10)
                rows.append(dict(frame=i, x=x if seen else -1, y=y if seen else -1,
                                 bbox=[x-14, y-9, 28, 18] if seen else [0, 0, 28, 18],
                                 observed=seen, state="tracked" if seen else "lost"))
        finally:
            writer.release()
        self.result = dict(video=dict(fps=30, width=220, height=140, frames=11),
                           cars=[dict(samples=rows)])
        return rows

    def check(self, allowed=None):
        progress = []
        returned = refine(self.video, self.result, Event(),
                          lambda value, message: progress.append(value), allowed=allowed)
        self.assertIs(returned, self.result)
        self.assertEqual(progress[-1], 1)
        self.assertEqual(progress, sorted(progress))
        json.dumps(returned, allow_nan=False)
        return returned["bidirectional"]

    def test_visible_bend_is_measured_in_both_directions(self):
        rows = self.clip()
        original = copy.deepcopy(rows)
        stats = self.check()
        self.assertEqual(stats["accepted"], 7)
        self.assertEqual(rows[:2]+rows[9:], original[:2]+original[9:])
        for row in rows[2:9]:
            self.assertEqual(row["state"], "bidirectional")
            self.assertTrue(row["observed"])
            self.assertEqual(row["original_state"], "lost")
            self.assertLess(math.dist((row["x"], row["y"]), self.center(row["frame"])), 1)
        self.assertGreater(rows[5]["y"], rows[1]["y"]+5)  # No linear interpolation.

    def test_occluded_frames_and_an_unconfirmed_detection_stay_missing(self):
        rows = self.clip(hidden=range(2, 9))
        rows[4]["recovery"] = dict(x=87, y=60, score=.98)
        before = copy.deepcopy(rows)
        self.assertEqual(self.check()["accepted"], 0)
        self.assertEqual(rows, before)

    def test_only_visible_part_of_a_gap_can_be_recovered(self):
        rows = self.clip(hidden=range(4, 7))
        self.assertEqual(self.check()["accepted"], 4)
        self.assertEqual([row["frame"] for row in rows if not row["observed"]], [4, 5, 6])

    def test_mismatched_recording_rejected_before_commit(self):
        self.clip()
        self.result["video"]["width"] = 500
        before = copy.deepcopy(self.result)
        with self.assertRaisesRegex(ValueError, "width"):
            self.check()
        self.assertEqual(self.result, before)

    def test_long_gap_cannot_bootstrap_itself(self):
        rows = self.clip()
        self.result["video"]["fps"] = 5
        self.assertEqual(self.check()["skipped"], 7)
        self.assertTrue(all(not row["observed"] for row in rows[2:9]))

    def test_manual_correction_or_invalid_anchor_breaks_the_interval(self):
        for change in (dict(state="corrected"), dict(state="initialized"),
                       dict(bbox=[152, 53, 1, 1]), dict(frame=15)):
            with self.subTest(change=change):
                rows = self.clip()
                rows[9].update(change)
                before = copy.deepcopy(rows)
                self.assertEqual(self.check()["attempted"], 0)
                self.assertEqual(rows, before)

    def test_short_clip_with_no_second_anchor_is_unchanged(self):
        rows = self.clip()
        del rows[9:]
        self.assertEqual(self.check()["attempted"], 0)

    def test_track_mask_uses_absolute_frame_numbers(self):
        rows = self.clip()
        del rows[0]
        self.check(lambda point, frame: frame != 5)
        self.assertFalse(rows[4]["observed"])
        self.assertTrue(rows[5]["observed"])

    def test_other_car_or_ambiguous_claims_block_recovery(self):
        rows = self.clip()
        other = copy.deepcopy(rows)
        x, y = self.center(4)
        other[4].update(observed=True, x=x, y=y, bbox=[x-14, y-9, 28, 18], state="tracked")
        self.result["cars"].append(dict(samples=other))
        self.check()
        self.assertFalse(rows[4]["observed"])
        self.assertFalse(rows[5]["observed"])
        self.assertFalse(other[5]["observed"])

    def test_cancellation_does_not_commit_partial_changes(self):
        self.clip()
        original = copy.deepcopy(self.result)
        stop = Event()
        refine(self.video, self.result, stop, lambda value, message: stop.set())
        self.assertEqual(self.result, original)
