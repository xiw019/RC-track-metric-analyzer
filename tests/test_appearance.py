import math
import unittest

import cv2
import numpy as np

from src.core.appearance import AppearanceHead, Learner, trustworthy
from src.core.traffic import TrafficTracker


def synthetic_tracklets(seed=0, cars=5, dim=40, per=10):
    """Several cars, each seen in several tracklets. Tracklets in one window share frames."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 1, (cars, dim))
    X, spans, owner = [], [], []
    for window in range(8):
        present = rng.choice(cars, 3, replace=False)
        for car in present:
            X.append((centres[car] + .35*rng.normal(0, 1, (per, dim))).astype(np.float32))
            spans.append((100*window, 100*window + 60))
            owner.append(int(car))
    return X, spans, np.array(owner)


def unit_mean(head, x):
    e = head(x).mean(0)
    return e / np.linalg.norm(e)


class AppearanceHeadTests(unittest.TestCase):
    def test_learns_identity_from_constraints_only(self):
        X, spans, owner = synthetic_tracklets()
        head = AppearanceHead(X[0].shape[1], seed=0).fit(X, spans, steps=2400,
                                                         done=lambda h: trustworthy(h, X, spans))
        self.assertTrue(head.trusted)
        # Same car in different, never co-occurring tracklets: similar.
        means = np.stack([unit_mean(head, x) for x in X])
        sim = means @ means.T
        same = sim[(owner[:, None] == owner[None]) & ~np.eye(len(X), dtype=bool)]
        diff = sim[owner[:, None] != owner[None]]
        self.assertGreater(np.median(same), .75)
        self.assertLess(np.quantile(diff, .95), .75)

    def test_training_is_reproducible(self):
        X, spans, _ = synthetic_tracklets(seed=1)
        a = AppearanceHead(X[0].shape[1], seed=3).fit(X, spans, steps=200)
        b = AppearanceHead(X[0].shape[1], seed=3).fit(X, spans, steps=200)
        np.testing.assert_array_equal(a(X[0]), b(X[0]))

    def test_refuses_a_head_that_mixes_co_occurring_tracklets(self):
        X, spans, _ = synthetic_tracklets(seed=2)
        head = AppearanceHead(X[0].shape[1], seed=0)
        head.mu, head.sd = np.zeros(X[0].shape[1], np.float32), np.ones(X[0].shape[1], np.float32)
        head.W2[:] = 0
        head.b2[:] = 1          # every input maps to one point
        self.assertFalse(trustworthy(head, X, spans))

    def test_learner_needs_enough_tracklets(self):
        learner = Learner(400)
        road = np.full((200, 400, 3), 45, np.uint8)
        from src.core.traffic import _Foreground
        foreground = _Foreground(road)
        for t in range(1, 40):
            image = road.copy()
            cv2.rectangle(image, (20+5*t, 80), (37+5*t, 89), (220, 220, 220), -1)
            regions = foreground.extract(image)
            learner.observe(t, regions, image, foreground.gain)
        self.assertIsNone(learner.fit())


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.road = np.full((200, 400, 3), 45, np.uint8)
        self.red = (146, 140, 245)

    def frame(self, *cars):
        image = self.road.copy()
        for x, y, color in cars:
            cv2.rectangle(image, (int(x)-9, int(y)-5), (int(x)+8, int(y)+4), color, -1)
        return image

    def run_merge(self, other):
        """A drives into a parked body B. Then B drives off down-left and A goes on."""
        white = (220, 220, 220)
        far = [(330, 160, self.red), (60, 160, (130, 235, 126))]

        def scene(t):
            ax = 80 + 6*t
            bx, by = (152, 85) if t <= 16 else (152 - 4*(t-16), 85 + 6*(t-16))
            return (ax, 85, white), (bx, by, other)

        a, b = scene(0)
        tracker = TrafficTracker.try_create(self.frame(a, b, *far), [(a[0]-9, a[1]-5, 18, 10)],
                                            self.road, 60.)
        rows = []
        for t in range(1, 30):
            a, b = scene(t)
            row, = tracker.update(self.frame(a, b, *far), t)
            rows.append((t, row, a, b))
        return tracker, rows

    def test_merge_never_continues_on_the_other_body(self):
        for other in ((220, 220, 220), (60, 200, 60)):
            with self.subTest(other=other):
                tracker, rows = self.run_merge(other)
                # After the bodies separate, the track is on its own car again.
                self.assertTrue(all(row.observed and math.dist(row.point, a[:2]) < 4
                                    for t, row, a, b in rows if t >= 20), rows[-1])
                for t, row, a, b in rows:
                    if row.observed and math.dist(a[:2], b[:2]) > 24:
                        self.assertLess(math.dist(row.point, a[:2]), 8, (t, row, a, b))

    def test_distinct_paint_resolves_the_split(self):
        tracker, rows = self.run_merge((60, 200, 60))
        late = [row for t, row, a, b in rows if t >= 26]
        self.assertTrue(all(row.observed for row in late), late)


class FlipTests(unittest.TestCase):
    """A car turns over in place while a car with the same paint drives past it."""

    def test_track_never_moves_to_the_passing_car(self):
        road = np.full((200, 400, 3), 45, np.uint8)
        red, under = (146, 140, 245), (95, 95, 100)
        far = [(330, 160, (130, 235, 126)), (60, 160, (220, 220, 220))]

        def draw(image, x, y, color, w=18, h=10, angle=0):
            cv2.fillPoly(image, [cv2.boxPoints(((x, y), (w, h), angle)).astype(np.int32)], color)

        def scene(t, other):
            if t < 14:
                a = (80 + 6*t, 85, red, 18, 10, 0)
            elif t <= 24:          # tumbling: shape, angle and visible paint change
                k = t - 14
                a = (158, 85, under if k % 4 in (1, 2) else red, 18 - 6*(k % 2), 10 + 4*(k % 2), 35*k)
            else:
                a = (158 + 6*(t-24), 85, red, 18, 10, 0)
            return a, (300 - 7*t, 104, other, 18, 10, 0)

        def frame(a, b):
            image = road.copy()
            for x, y, color in far:
                draw(image, x, y, color)
            draw(image, *b)
            draw(image, *a)
            return image

        for other in (red, (60, 200, 60)):
            with self.subTest(other=other):
                a, b = scene(0, other)
                tracker = TrafficTracker.try_create(frame(a, b), [(a[0]-9, a[1]-5, 18, 10)], road, 60.)
                late = []
                for t in range(1, 40):
                    a, b = scene(t, other)
                    row, = tracker.update(frame(a, b), t)
                    if row.observed:
                        self.assertLess(math.dist(row.point, a[:2]), math.dist(row.point, b[:2]), (t, row))
                    if t >= 30:
                        late.append(row.observed)
                self.assertTrue(all(late), 'the car must come back after it lands')


class FlipStressTests(unittest.TestCase):
    """Random scenes: a car turns over and a car of the same or a near paint passes it.

    experiments/multi_car_reid/flip_stress.py runs the same scenes on other
    versions of the tracker.
    """
    ROAD = np.full((240, 480, 3), 45, np.uint8)
    PAINTS = [(146, 140, 245), (130, 235, 126), (220, 220, 220), (235, 150, 90), (90, 200, 230)]
    UNDER = (95, 95, 100)

    @staticmethod
    def draw(image, x, y, color, w=18, h=10, angle=0):
        cv2.fillPoly(image, [cv2.boxPoints(((x, y), (w, h), angle)).astype(np.int32)], color)

    def scene(self, seed):
        rng = np.random.default_rng(seed)
        paint = self.PAINTS[rng.integers(len(self.PAINTS))]
        t0, duration = int(rng.integers(12, 25)), int(rng.integers(6, 21))
        y, speed = float(rng.uniform(60, 120)), float(rng.uniform(4, 7))
        stop = 60 + speed*t0
        near = paint if rng.random() < .7 else tuple(int(np.clip(c + rng.integers(-25, 26), 0, 255)) for c in paint)
        offset = float(rng.uniform(12, 35)) * (1 if rng.random() < .5 else -1)
        speed_b, pass_t = float(rng.uniform(5, 8)), t0 + rng.integers(0, duration)
        others = [c for c in self.PAINTS if c != paint]
        far = [(40 + 380*rng.random(), 200 + 20*rng.random(), others[k % len(others)]) for k in range(2)]

        def at(t):
            if t < t0:
                a = (60 + speed*t, y, paint, 18, 10, 0)
            elif t <= t0 + duration:
                k = t - t0
                a = (stop, y, self.UNDER if k % 4 in (1, 2) else paint, 18 - 6*(k % 2), 10 + 4*(k % 2), 35*k)
            else:
                a = (stop + speed*(t - t0 - duration), y, paint, 18, 10, 0)
            return a, (stop + speed_b*(pass_t - t), y + offset, near, 18, 10, 0)
        return at, far, t0 + duration

    def frame(self, a, b, far):
        image = self.ROAD.copy()
        for x, y, color in far:
            self.draw(image, x, y, color)
        if -20 < b[0] < image.shape[1] + 20:
            self.draw(image, *b)
        self.draw(image, *a)
        return image

    def test_turned_over_car_keeps_its_identity(self):
        wrong, scenes, recovered = 0, 0, 0
        for seed in range(60):
            at, far, landed = self.scene(seed)
            a, b = at(0)
            boxes = [(a[0]-9, a[1]-5, 18, 10)] + [(x-9, y-5, 18, 10) for x, y, _ in far]
            tracker = TrafficTracker.try_create(self.frame(a, b, far), boxes, self.ROAD, 60.)
            if tracker is None:
                continue
            scenes += 1
            late = []
            for t in range(1, landed + 25):
                a, b = at(t)
                row = tracker.update(self.frame(a, b, far), t)[0]
                wrong += row.observed and math.dist(row.point, b[:2]) < math.dist(row.point, a[:2])
                if t >= landed + 12:
                    late.append(row.observed and math.dist(row.point, a[:2]) < 8)
            recovered += all(late)
        self.assertGreaterEqual(scenes, 40)
        self.assertLessEqual(wrong, 1)
        self.assertEqual(recovered, scenes)


if __name__ == '__main__':
    unittest.main()
