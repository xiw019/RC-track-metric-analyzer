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
                if other == (220, 220, 220):
                    self.assertGreater(tracker.merges, 0)
                for t, row, a, b in rows:
                    if row.observed and math.dist(a[:2], b[:2]) > 24:
                        self.assertLess(math.dist(row.point, a[:2]), 8, (t, row, a, b))

    def test_distinct_paint_resolves_the_split(self):
        tracker, rows = self.run_merge((60, 200, 60))
        late = [row for t, row, a, b in rows if t >= 26]
        self.assertTrue(all(row.observed for row in late), late)


if __name__ == '__main__':
    unittest.main()
