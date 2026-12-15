import tempfile
import unittest
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from src.core.rf_recovery.reacquire import STEP, lost_runs, motion_limits, reacquire

FRAMES = 120
GAP = range(30, 90)


def position(t):
    return 40 + 4 * t, 120 + 30 * np.sin(t / 20)


def row(t, observed, state="tracked"):
    x, y = position(t)
    return dict(frame=t, x=x, y=y, bbox=[x - 12, y - 7, 24, 14], observed=observed,
                state=state if observed else "lost")


def video(folder, imposter=False):
    """A white car on a grey floor. An orange car may drive nearby."""
    path = Path(folder) / "race.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 240))
    for t in range(FRAMES):
        image = np.full((240, 640, 3), 90, np.uint8)
        x, y = map(round, position(t))
        cv2.rectangle(image, (x - 12, y - 7), (x + 12, y + 7), (245, 245, 245), -1)
        if imposter:
            cv2.rectangle(image, (x - 12, y + 40), (x + 12, y + 54), (20, 120, 250), -1)
        writer.write(image)
    writer.release()
    return path


def result(right=True):
    samples = [row(t, t not in GAP, "initialized" if t == 0 else "tracked") for t in range(FRAMES)]
    if not right:
        samples = samples[:GAP.stop]
    return dict(cars=[dict(id=1, name="White", samples=samples)])


class Detector:
    """Stand-in for RF-DETR: sees boxes drawn in the frame near the crop centre."""

    def __init__(self, score=.95, colour=None):
        self.score, self.colour = score, colour

    def __call__(self, frame, prior, gray, backgrounds, *, multiple=False, threshold=.9):
        if self.score < threshold:
            return []
        bright = (gray > 200) if self.colour is None else cv2.inRange(frame, *self.colour) > 0
        count, _, stats, xy = cv2.connectedComponentsWithStats(bright.astype(np.uint8))
        hits = []
        for i in range(1, count):
            if stats[i, 4] >= 20 and np.hypot(*(xy[i] - prior[:2])) <= 96:
                x, y, w, h = map(float, stats[i, :4])
                hits.append(dict(x=x + w / 2, y=y + h / 2, bbox=[x, y, w, h], score=self.score))
        return hits


def run(path, data, predict):
    cap = cv2.VideoCapture(str(path))
    try:
        backgrounds = []
        for i in (10, 40, 70, 100, 115):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            backgrounds.append(cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY))
        return reacquire(cap, data, Event(), lambda *_: None, predict, backgrounds)
    finally:
        cap.release()


class LongGapTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_runs_longer_than_short_recovery_are_searched(self):
        car = result()["cars"][0]
        [(left, right, frames)] = list(lost_runs(car))
        self.assertEqual((left["frame"], right["frame"], frames[0], frames[-1]), (29, 90, 30, 89))
        car["samples"][50].update(observed=True, state="corrected")
        self.assertEqual([r[1]["frame"] for r in lost_runs(car)], [50, 90])
        # A gap short recovery already covers is left to it.
        short = dict(samples=[row(t, t not in range(30, 40)) for t in range(60)])
        self.assertEqual(list(lost_runs(short)), [])

    def test_top_speed_comes_from_measured_steps(self):
        size, speed = motion_limits(result()["cars"][0])
        self.assertEqual(size, 24)
        self.assertGreater(speed, 4 * 1.4)
        self.assertLess(speed, 4 * 2)

    def test_detected_car_is_found_every_step_on_its_path(self):
        data = result()
        found = run(video(self.tmp.name), data, Detector())
        self.assertEqual([r["frame"] for r, _ in found], list(range(29 + STEP, 88, STEP)))
        for r, hit in found:
            self.assertLess(np.hypot(hit["x"] - position(r["frame"])[0], hit["y"] - position(r["frame"])[1]), 3)
            self.assertEqual((hit["source"], hit["search"]), ("detector", "long gap"))
        self.assertFalse(any(r["observed"] for r, _ in found), "reacquire must not change the result")

    def test_blurred_car_continues_by_motion_after_a_detected_car(self):
        # The detector scores the car at the last sighting but not in the gap.
        class Fading(Detector):
            def __call__(self, frame, prior, gray, backgrounds, **kw):
                return super().__call__(frame, prior, gray, backgrounds, **kw) if prior[2] == 1 else []
        found = run(video(self.tmp.name), result(), Fading(score=.6))
        self.assertGreater(len(found), 4)
        self.assertTrue(all(hit["source"] == "motion" for _, hit in found))
        for r, hit in found:
            self.assertLess(np.hypot(hit["x"] - position(r["frame"])[0], hit["y"] - position(r["frame"])[1]), 4)

    def test_motion_alone_never_extends_a_track_the_detector_does_not_see(self):
        self.assertEqual(run(video(self.tmp.name), result(), Detector(score=.3)), [])

    def test_a_different_car_nearby_is_not_taken(self):
        # Only the orange car is detected. It is reachable but looks different.
        orange = ((0, 100, 230), (60, 150, 255))
        found = run(video(self.tmp.name, imposter=True), result(), Detector(colour=orange))
        self.assertTrue(all(hit["source"] == "motion" for _, hit in found))
        self.assertEqual(found, [])

    def test_open_gap_at_the_end_is_searched_from_one_side(self):
        found = run(video(self.tmp.name), result(right=False), Detector())
        self.assertEqual(found[0][0]["frame"], 29 + STEP)
        self.assertEqual(found[-1][0]["frame"], 29 + 7 * STEP)


if __name__ == "__main__":
    unittest.main()
