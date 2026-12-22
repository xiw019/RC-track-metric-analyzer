import math
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from src.core.appearance import AppearanceHead, Learner, _Chain, trustworthy
from src.core.traffic import TrafficTracker, _Region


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
    def test_self_check_encodes_each_view_once_and_counts_shared_endpoints(self):
        head = Mock(side_effect=lambda x: x)
        tracks = [np.tile([1., 0.], (5, 1)), np.tile([0., 1.], (6, 1))]
        self.assertTrue(trustworthy(head, tracks, [(0, 5), (5, 10)]))
        self.assertEqual(head.call_count, 2)
        self.assertFalse(trustworthy(head, tracks, [(0, 4), (5, 10)]))
        self.assertFalse(trustworthy(head, [], []))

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


class AppearanceReturnTests(unittest.TestCase):
    def setUp(self):
        self.road = np.full((200, 400, 3), 45, np.uint8)
        self.image = self.road.copy()
        for x, paint in [(80, (146, 140, 245)), (145, (130, 235, 126)), (200, (220, 220, 220))]:
            self.image[80:90, x:x+18] = paint
        self.boxes = [(80, 80, 18, 10), (145, 80, 18, 10)]
        self.tracker = self.make_tracker(600)
        self.car = self.tracker.cars[0]
        # Use perfectly separated vectors to exercise the return guards alone.
        self.tracker.appearance = lambda x: x
        self.tracker.memory = [[np.array([1., 0.])], [np.array([0., 1.])]]

    def make_tracker(self, frames):
        return TrafficTracker.try_create(self.image, self.boxes, self.road, 60.,
                                         learn_appearance=True, frame_count=frames)

    def test_current_views_are_reused_until_learning_or_refit(self):
        tracker = self.tracker
        tracker.appearance = Mock(side_effect=lambda x: x)
        vector = np.array([.8, .6])
        tracker.current[0].append(vector)
        for _ in range(3):
            self.assertAlmostEqual(tracker._similarity(0, vector), 1.)
        self.assertEqual(tracker.appearance.call_count, 1)
        self.car.streak = 4
        region = _Region((89, 85), self.boxes[0], self.car.area, 100., self.car.anchor,
                         vector=np.array([1., 0.]))
        tracker._remember([object(), object()], [(0, 0)], [region], self.image, None, 3)
        self.assertEqual(len(tracker.current[0]), 2)
        self.assertLess(tracker._similarity(0, vector), 1.)
        tracker.seed_vectors = [np.array([1., 0.]), np.array([0., 1.])]
        tracker.learner = Mock()
        tracker.learner.fit.return_value = lambda x: -x
        tracker._learn([], self.image, None, 300)
        self.assertLess(tracker._similarity(0, vector), 0.)

    def test_closed_runs_keep_the_seed_and_match_full_reembedding(self):
        tracker = self.tracker
        tracker.seed_vectors = [views[0] for views in tracker.memory]
        tracker.appearance = Mock(side_effect=lambda x: x)
        for k in range(13):
            tracker.current[0] = [np.array([1., float(k)])]
            tracker._remember([None, object()], [], [], self.image, None, k)
        self.assertEqual(tracker.appearance.call_count, 13)
        self.assertEqual(len(tracker.memory[0]), 11)
        np.testing.assert_array_equal(tracker.memory[0], tracker._embed_runs(0))

    def test_two_missing_cars_share_one_region_score_for_this_frame_only(self):
        tracker = self.tracker
        tracker.appearance = Mock(side_effect=lambda x: x)
        for car in tracker.cars:
            car.project(20)
        for i in (0, 1):
            region = _Region((89, 85), self.boxes[0], 180, 100., self.car.anchor,
                             vector=np.eye(2)[i])
            costs = np.zeros((2, 1))
            tracker._confirm_returns(costs, [region], self.image, None)
            self.assertEqual(costs[i, 0], 0.)
            self.assertTrue(np.isinf(costs[1-i, 0]))
        self.assertEqual(tracker.appearance.call_count, 2)

    def test_collection_stops_after_last_usable_fit(self):
        short = self.make_tracker(301)
        self.assertIsNone(short.learner)
        self.assertEqual(short.appearance_status, 'short')
        normal = self.make_tracker(900)
        self.assertEqual(normal.fit_at, [300])
        normal._learn([], self.image, None, 300)
        self.assertIsNone(normal.learner)
        self.assertEqual(normal.appearance_status, 'fallback')
        self.assertEqual(self.make_tracker(3000).fit_at, [300, 2400])

    def return_at(self, t, size=18, existed=False):
        point = (89 + 6*t, 85)
        region = _Region(point, (point[0]-9, 80, size, 10), 180, 100., self.car.anchor,
                         vector=np.array([1., 0.]))
        if t == 2:
            self.body = _Chain(t, region)
            if existed:
                self.body.start = 0
                self.body.path[:0] = [(130, 85), (116, 85)]
        else:
            self.body.path.append(point)
            self.body.end = t
        self.tracker.body_of = [self.body]
        output = [None, object()]
        self.tracker._reacquire(output, [], [region], self.image, None, t)
        return output[0]

    def test_clear_views_restore_the_current_location_and_only_the_confirmed_frames(self):
        for t in range(2, 6):
            self.assertIsNone(self.return_at(t))
        sample = self.return_at(6)
        self.assertEqual((sample.frame_idx, sample.point), (6, (125, 85)))
        self.assertEqual([r.frame_idx for r in self.tracker.revisions[0]], [3, 4, 5])
        self.assertEqual(self.tracker.returns, 1)
        self.assertIn(self.body, self.tracker.owned)
        self.assertEqual(self.tracker.trails[0][-1], (6, sample.point))

    def test_return_cannot_reuse_a_body_present_before_the_gap(self):
        for t in range(2, 25):
            self.assertIsNone(self.return_at(t, existed=True))
        self.assertLessEqual(len(self.tracker.strays[self.body].views), 8)

    def test_blocked_identity_cannot_be_recovered_by_appearance(self):
        self.car.blocked_until = 8
        for t in range(2, 10):
            self.assertIsNone(self.return_at(t))
        self.assertFalse(self.tracker.revisions)

    def test_invalid_current_size_cannot_reuse_a_previous_position(self):
        self.tracker.memory.reverse()
        for t in range(2, 7):
            self.assertIsNone(self.return_at(t))
        self.tracker.memory.reverse()
        self.assertIsNone(self.return_at(7, size=60))
        self.assertFalse(self.tracker.revisions)


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.road = np.full((200, 400, 3), 45, np.uint8)
        self.red = (146, 140, 245)

    def frame(self, *cars):
        image = self.road.copy()
        for x, y, color in cars:
            cv2.rectangle(image, (int(x)-9, int(y)-5), (int(x)+8, int(y)+4), color, -1)
        return image

    def test_moving_car_can_share_a_joined_region_but_not_follow_a_passing_car(self):
        image = self.frame((100, 80, self.red), (126, 80, self.red), (200, 140, self.red))
        tracker = TrafficTracker.try_create(image, [(91, 75, 18, 10)], self.road, 60.)
        car = tracker.cars[0]
        car.last_t, car.streak = 4, 4
        tracker.t = 5
        tracker.trails[0].extend([(3, (93, 80)), (4, (100, 80))])
        shared = _Region((116, 80), (100, 75, 32, 10), 320, car.contrast, car.paint)
        passing = _Chain(3, shared)
        passing.path = [(132, 80), (126, 80), shared.point]
        passing.end = 5
        tracker.body_of = tracker.recent = [passing]
        for velocity, keep in [((7., 0.), True), ((0., 0.), False), ((0., 8.), False)]:
            with self.subTest(velocity=velocity):
                car.velocity = velocity
                car.project(5)
                costs = np.array([[.7]])
                tracker._refuse_continuations(costs, [shared])
                self.assertEqual(math.isfinite(costs[0, 0]), keep)

        # Two visible regions remain separate even when the boxes overlap.
        car.velocity = (7., 0.)
        car.project(5)
        apart = _Region((104, 80), (95, 75, 18, 10), 180, car.contrast, car.paint)
        tracker.body_of = [passing, _Chain(5, apart)]
        costs = np.array([[.7, .2]])
        tracker._refuse_continuations(costs, [shared, apart])
        self.assertTrue(math.isinf(costs[0, 0]))
        self.assertEqual(costs[0, 1], .2)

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
