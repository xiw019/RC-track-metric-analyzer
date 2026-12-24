import math
import unittest
from unittest.mock import patch

import numpy as np

from src.core.joint_tracker import JointTracker, MotionIMM, _assign, _describe, _variances
from src.core.reid import IdentityGallery, describe


class KalmanCV:
    """Constant-velocity filter in pixels and frames, with white acceleration.

    Both axes share the same position/velocity covariance. The two columns
    of the state are independent x and y filters. Call predict once per
    frame and only call correct when a measurement is available.
    """
    def __init__(self, point, size: float = 20., fps: float = 30.):
        self._state = np.array([point, (0., 0.)], dtype=float)
        self._r, self._q, velocity_var = _variances(size, fps)
        self._cov = np.diag([self._r, velocity_var])

    @property
    def position(self):
        return tuple(map(float, self._state[0]))

    @property
    def velocity(self):
        return tuple(map(float, self._state[1]))

    @property
    def uncertainty(self) -> float:
        return math.sqrt(self._cov[0, 0])

    def predict(self, dt: float = 1.):
        if dt <= 0:
            raise ValueError("Time must advance.")
        transition = np.array([[1., dt], [0., 1.]])
        noise = self._q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        self._state = transition @ self._state
        self._cov = transition @ self._cov @ transition.T + noise
        return self.position

    def correct(self, point):
        gain = self._cov[:, 0] / (self._cov[0, 0] + self._r)
        self._state += np.outer(gain, point - self._state[0])
        self._cov -= np.outer(gain, self._cov[0])
        return self.position


class KalmanTests(unittest.TestCase):
    def test_imm_switches_to_maneuver_then_returns_to_smooth_motion(self):
        model = MotionIMM((0, 0))
        baseline = KalmanCV((0, 0))
        for i in range(1, 10):
            for motion in (model, baseline):
                motion.predict()
                motion.correct((10*i, 0))
        self.assertGreater(model.mode_probabilities[0], .9)
        for motion in (model, baseline):
            motion.predict()
            motion.correct((90, 10))  # a right-angle turn
        self.assertGreater(model.mode_probabilities[1], .9)
        truth = np.array((90, 20))
        self.assertLess(np.linalg.norm(truth - model.predict()),
                        np.linalg.norm(truth - baseline.predict()))
        model.correct(truth)
        for i in range(3, 12):
            model.predict()
            model.correct((90, 10*i))
        self.assertGreater(model.mode_probabilities[0], .9)
        np.testing.assert_allclose(model.velocity, (0, 10), atol=.05)

    def test_imm_long_gap_and_likelihood_underflow(self):
        model = MotionIMM((10, 20), size=15, fps=60)
        for i in range(1, 10):
            model.predict()
            model.correct((10+3*i, 20-i))
        before = model.uncertainty
        model.predict(dt=600)
        self.assertGreater(model.uncertainty, 100*before)
        np.testing.assert_allclose(model.mode_probabilities, (.75, .25), atol=.001)
        np.testing.assert_allclose(model.correct((450, 900)), (450, 900), atol=.01)
        self.assertLess(model.uncertainty, 2.)
        # Both ordinary Gaussian likelihoods round to zero for this surprise.
        for target in ((450, 900), (450, 900), (20000, -10000), (441, 870)):
            model.predict()
            model.correct(target)
            self.assertTrue(np.isfinite([*model.position, *model.velocity, model.uncertainty]).all())
            self.assertAlmostEqual(sum(model.mode_probabilities), 1.)
            self.assertGreater(min(model.mode_probabilities), 0.)
        with self.assertRaises(ValueError):
            model.predict(0)

    def test_missing_measurements_increase_uncertainty(self):
        motion = KalmanCV((10, 90), 18, 30)
        for frame in range(1, 7):
            motion.predict()
            motion.correct((10 + frame*8, 90 - frame*3))
        np.testing.assert_allclose(motion.velocity, (8, -3), atol=.05)
        baseline = motion.uncertainty
        predicted = motion.predict(dt=3)
        np.testing.assert_allclose(predicted, (82, 63), atol=.2)
        unobserved = motion.uncertainty
        self.assertGreater(unobserved, baseline)
        motion.correct((81, 65))
        self.assertLess(motion.uncertainty, unobserved)
        self.assertGreater(motion.position[1], 64)
        with self.assertRaises(ValueError):
            motion.predict(0)

    def test_global_assignment_and_abstention(self):
        # Greedy matching takes the top left and strands the second car.
        costs = np.array([[.14, .26], [.19, np.inf]])
        self.assertCountEqual(_assign(costs, .85), [(0, 1), (1, 0)])
        self.assertEqual(_assign(np.array([[.22], [.22]]), .85), [])
        self.assertEqual(_assign(np.array([[.22, .24], [.24, .22]]), .85), [])
        self.assertEqual(_assign(np.array([[.22, .60], [.22, .15]]), .85),
                         [(0, 0), (1, 1)])
        self.assertEqual(_assign(np.array([[np.inf, .98]]), .85), [])


class IdentityTests(unittest.TestCase):
    def test_paint_features_follow_the_car_through_a_turn(self):
        body = np.full((14, 30, 3), (30, 220, 230), np.uint8)
        body[4:10, 4:14] = (230, 100, 55)
        mask = np.ones(body.shape[:2], bool)
        reference = describe(body, mask)
        for i in range(1, 4):
            other = describe(np.rot90(body, i), np.rot90(mask, i))
            self.assertGreater(reference @ other, .99)

    def test_gallery_learns_clear_views_and_keeps_the_seed(self):
        # Orthogonal components model different markings seen at each turn.
        axes = np.eye(12)
        gallery = IdentityGallery(axes[:2])
        gallery.learn(0, axes[1], gallery.compare(axes[1]))
        gallery.learn(0, axes[2], gallery.compare(axes[2]))
        self.assertEqual(len(gallery.views[0]), 1)
        for extra in axes[2:]:
            view = .9 * axes[0] + np.sqrt(.19) * extra
            before = gallery.compare(view)
            self.assertTrue(before.distinct(0))
            gallery.learn(0, view, before)
            after = gallery.compare(view)
            self.assertAlmostEqual(after.similarity[0], 1.)
            self.assertGreater(after.margin[0], before.margin[0])
        self.assertEqual([len(group) for group in gallery.views], [8, 1])
        np.testing.assert_array_equal(gallery.views[0][0], axes[0])


class JointTrackerTests(unittest.TestCase):
    def setUp(self):
        self.road = np.full((128, 256, 3), 45, np.uint8)
        self.yellow = (30, 220, 230)
        self.blue = (230, 100, 55)

    @staticmethod
    def box(x, y):
        return x-9, y-5, 18, 10

    def scene(self, t, colour=None, lane=64, hide_first=False, speed=8):
        image = self.road.copy()
        cars = [(32 + t*speed, 64, self.yellow), (224 - t*speed, lane, colour or self.blue)]
        for i, (x, y, paint) in enumerate(cars):
            if i == 0 and hide_first:
                continue
            image[y-5:y+5, x-9:x+9] = paint
        return image

    def tracker(self, colour=None, lane=64):
        first = self.scene(0, colour, lane)
        return JointTracker(first, [self.box(32, 64), self.box(224, lane)], self.road, 30)

    def test_crossing_with_complete_overlap_preserves_both_ids(self):
        for paint in (self.blue, self.yellow):
            with self.subTest(paint=paint):
                tracker = self.tracker(paint)
                self.assertEqual([s.point for s in tracker.initial_samples], [(32, 64), (224, 64)])
                for t in range(1, 21):
                    a, b = tracker.update(self.scene(t, paint), t)
                    if t == 12:  # only one car visible
                        self.assertFalse(a.observed and b.observed)
                    if abs(t - 12) > 2:
                        self.assertTrue(a.observed and b.observed, (t, a, b))
                    for sample, expected in ((a, 32+t*8), (b, 224-t*8)):
                        if sample.observed:
                            self.assertAlmostEqual(sample.point[0], expected, delta=4.)

    def test_occlusion_requires_consistent_reentry_and_does_not_steal_other_id(self):
        tracker = self.tracker(lane=92)
        for t in range(1, 15):
            hidden = 4 <= t < 12
            a, b = tracker.update(self.scene(t, lane=92, hide_first=hidden), t)
            self.assertTrue(b.observed)
            self.assertAlmostEqual(b.point[0], 224-8*t, delta=2.)
            if hidden:
                self.assertFalse(a.observed)
            if t == 11:
                self.assertEqual(a.state, "lost")
            if t == 12:
                self.assertEqual(a.state, "candidate")
                self.assertFalse(a.observed)
            if t == 13:
                self.assertEqual(a.state, "reacquired")
                self.assertAlmostEqual(a.point[0], 32+8*t, delta=2.)

    def test_identical_bright_cars_and_merged_motion_lock_boxes(self):
        self.yellow = (205, 205, 205)
        tracker = self.tracker(self.yellow)
        for t in range(1, 20):
            a, b = tracker.update(self.scene(t, self.yellow), t)
            if t == 12:
                self.assertFalse(a.observed and b.observed)
            if abs(t - 12) >= 3:
                self.assertTrue(a.observed and b.observed)
                self.assertAlmostEqual(a.point[0], 32+8*t, delta=4.)
                self.assertAlmostEqual(b.point[0], 224-8*t, delta=4.)

    def test_reid_beyond_motion_gate_needs_distinct_markings_and_motion(self):
        road = np.full((200, 880, 3), 45, np.uint8)

        def scene(x, y, identical=False):
            frame = road.copy()
            for index, (cx, cy) in enumerate(((x, 62), (y, 138))):
                body = frame[cy-8:cy+8, cx-16:cx+16]
                body[:] = self.blue
                # Exactly equal colour counts, different paint layout.
                if index == 0 or identical:
                    body[:, :16] = self.yellow
                else:
                    body[:, 8:24] = self.yellow
            return frame

        for identical in (False, True):
            with self.subTest(identical=identical):
                tracker = JointTracker(scene(80, 800, identical),
                                       [(64, 54, 32, 16), (784, 130, 32, 16)], road, 30)
                for t in range(1, 19):
                    tracker.update(road, t)
                # Reappear in reverse order, outside both local search areas.
                for t in (19, 20):
                    rows = tracker.update(scene(488, 392, identical), t)
                    self.assertFalse(any(s.observed for s in rows))
                rows = tracker.update(scene(494, 386, identical), 21)
                if identical:
                    self.assertFalse(any(s.observed for s in rows))
                    self.assertEqual(tracker.reid_stats["reidentified"], 0)
                else:
                    self.assertEqual([s.state for s in rows], ["reacquired"] * 2)
                    self.assertAlmostEqual(rows[0].point[0], 494, delta=2.)
                    self.assertAlmostEqual(rows[1].point[0], 386, delta=2.)
                    self.assertEqual(tracker.reid_hits, {0, 1})
                    self.assertEqual(tracker.reid_stats["reidentified"], 2)
                self.assertEqual(tracker.reid_stats["views"], [1, 1])

    def test_exiting_cars_ignore_a_distant_moving_light(self):
        road = np.full((320, 640, 3), 42, np.uint8)

        def image(*points):
            frame = road.copy()
            for x, y in points:
                frame[y-5:y+5, x-9:x+9] = 201
            return frame

        tracker = JointTracker(image((605, 70), (605, 250)),
                               [self.box(605, 70), self.box(605, 250)], road, 30)
        for t in range(1, 4):
            tracker.update(image((605+t*8, 70), (605+t*8, 250)), t)
        for t in range(4, 13):
            samples = tracker.update(image((25+t*4, 40)), t)
            self.assertFalse(any(s.observed for s in samples))
        for t in range(13, 19):
            x = 625 - (t-13)*8
            a, b = tracker.update(image((x, 65), (x, 255)), t)
        self.assertTrue(a.observed and b.observed)
        self.assertAlmostEqual(a.point[1], 65, delta=3.)
        self.assertAlmostEqual(b.point[1], 255, delta=3.)

    def test_weak_pass_only_maintains_active_tracks(self):
        tracker = self.tracker(lane=92)
        weak = _describe(self.scene(0), self.road, (32, 64), self.box(32, 64), False)
        self.assertLess(weak.score, .60)
        with patch.object(tracker, "_detections", side_effect=[[weak], [], [weak]]):
            self.assertTrue(tracker.update(self.scene(0, lane=92), 1)[0].observed)
            self.assertFalse(tracker.update(self.road, 2)[0].observed)
            self.assertFalse(tracker.update(self.scene(0, lane=92), 3)[0].observed)
        self.assertEqual((tracker.high_matches, tracker.low_matches), (0, 1))

    def test_track_mask_applies_to_foreground_and_csrt(self):
        tracker = self.tracker(lane=92)
        a, b = tracker.update(self.scene(1, lane=92), 1, allowed=lambda pt: pt[1] > 80)
        self.assertFalse(a.observed)
        self.assertTrue(b.observed)
        recovered, _ = tracker.update(self.scene(2, lane=92), 2)
        self.assertEqual(recovered.state, "reacquired")
        with self.assertRaises(ValueError):
            tracker.update(self.scene(2, lane=92), 2)

    def test_paint_template_distinguishes_equal_colour_histograms(self):
        def look(horizontal):
            image = self.road.copy()
            patch = image[20:38, 20:38]
            patch[:] = self.blue
            if horizontal:
                patch[:9, :] = self.yellow
            else:
                patch[:, ::2] = self.yellow
            return _describe(image, self.road, (29, 29), (20, 20, 18, 18), True).look
        block, stripe = look(True), look(False)
        np.testing.assert_allclose(block.hist, stripe.hist)
        self.assertGreater(block.similarity(block), block.similarity(stripe) + .05)


if __name__ == "__main__":
    unittest.main()
