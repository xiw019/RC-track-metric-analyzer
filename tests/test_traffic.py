import unittest

import cv2
import numpy as np

from src.core.foreground import Foreground, Region
from src.core.traffic import TrafficTracker


class TrafficTests(unittest.TestCase):
    def setUp(self):
        self.road = np.full((200, 400, 3), 45, np.uint8)
        self.white = (220, 220, 220)
        self.green = (130, 235, 126)
        self.red = (146, 140, 245)

    @staticmethod
    def box(x, y):
        return (x-9, y-5, 18, 10)

    def frame(self, *cars):
        image = self.road.copy()
        for x, y, color in cars:
            cv2.rectangle(image, (x-9, y-5), (x+8, y+4), color, -1)
        return image

    def tracker(self, cars, selected):
        boxes = [self.box(*cars[i][:2]) for i in selected]
        return TrafficTracker.try_create(self.frame(*cars), boxes, self.road, 60.)

    def test_reused_images_match_fresh_masks_including_empty_frames(self):
        self.road[67:75, 96:101] = 250
        road = cv2.cvtColor(self.road, cv2.COLOR_BGR2GRAY)
        foreground = Foreground(self.road)
        kernel = np.ones((3, 3), np.uint8)
        for image in (self.frame((100, 70, self.green)), self.road, self.frame((0, 90, self.red))):
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            mask = cv2.threshold(cv2.absdiff(gray, road), 32, 255, cv2.THRESH_BINARY)[1]
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            foreground.extract(image)
            np.testing.assert_array_equal(foreground.gain, cv2.subtract(gray, road))
            np.testing.assert_array_equal(foreground.buffers[2], mask)
            np.testing.assert_array_equal(foreground.road, road)

    def test_preparation_retains_only_the_gain_of_each_individual_frame(self):
        foreground = Foreground(self.road)
        first = self.frame((80, 80, self.green))
        gain, regions = foreground.prepare(first)
        blank, other = foreground.prepare(self.road)
        self.assertFalse(np.shares_memory(gain, blank))
        self.assertTrue(gain[80, 80] > 0)
        self.assertFalse(blank.any())
        self.assertEqual([r.point for r in regions], [(80., 80.)])
        self.assertEqual(other, [])

    def test_distant_colour_match_cannot_displace_a_close_match(self):
        tracker = self.tracker([(90, 80, self.red), (160, 80, self.green),
                                (125, 140, self.white)], [0])
        car = tracker.cars[0]
        car.project(1)
        near = Region((91, 80), self.box(91, 80), 180, car.contrast, (0., 50.))
        far = Region((320, 80), self.box(320, 80), 180, car.contrast, car.anchor)
        for _ in range(4):
            costs = np.array([[.25, 12.]])
            tracker._doubt_after_split(costs, [near, far], None, None)
            self.assertEqual(costs[0, 0], .25)
        self.assertEqual(car.doubt, 0)

    def test_small_trailing_patch_cannot_stop_a_fast_car(self):
        tracker = self.tracker([(90, 80, self.red), (160, 80, self.green),
                                (125, 140, self.white)], [0])
        car = tracker.cars[0]
        car.velocity = (18., 0.)
        image = self.road.copy()
        image[75:85, 86:97] = self.red
        self.assertFalse(tracker.update(image, 1)[0].observed)
        row, = tracker.update(self.frame((126, 80, self.red)), 2)
        self.assertTrue(row.observed)
        self.assertEqual(row.point, (126., 80.))

    def test_recent_paint_can_recover_when_a_clear_run_matches_the_anchor(self):
        tracker = self.tracker([(90, 80, self.green), (160, 80, self.red),
                                (125, 140, self.white)], [0])
        car = tracker.cars[0]
        car.initial = car.anchor = (-15., -28.)
        car.paint = (-6., -17.)
        car.streak = 4
        for t, paint in enumerate([(-20., -35.), (-21., -38.), (-23., -41.)], 1):
            car.project(t)
            region = Region(car.last, car.box, car.area, car.contrast, paint)
            self.assertLess(car.cost(region), 1.)
            car.accept(t, region, isolated=False)
        self.assertLess(abs(car.paint[1] - car.anchor[1]), 3.)
        self.assertEqual(car.anchor, car.initial)

    def test_require_visible_targets_and_neighbors(self):
        cars = [(100, 70, self.white), (150, 80, self.green), (190, 90, self.red)]
        self.assertIsNone(self.tracker(cars[:2], [0]))
        self.assertIsNone(self.tracker(cars, [0, 0]))
        self.assertIsNone(self.tracker(cars + [(240, 100, (42, 42, 42))], [0, 3]))
        self.assertIsNone(TrafficTracker.try_create(self.frame(*cars), [self.box(100, 70)],
                                                   self.road, 60, allowed=lambda p: p[0] < 180))
        self.assertIsNotNone(self.tracker(cars, [0]))

    def test_single_selection_ignores_another_car_at_the_prediction(self):
        neighbors = [(155, 55, self.green), (165, 120, self.red)]
        tracker = self.tracker([(95, 82, self.white), *neighbors], [0])
        for t in range(1, 5):
            tracker.update(self.frame((95+6*t, 82, self.white), *neighbors), t)
        for t in range(5, 8):
            sample, = tracker.update(self.frame((95+6*t, 82, self.green), neighbors[1]), t)
            self.assertFalse(sample.observed)
        restored, = tracker.update(self.frame((143, 82, self.white), *neighbors), 8)
        self.assertEqual(restored.state, "reacquired")
        self.assertEqual(restored.point, (143., 82.))
        self.assertIsNone(tracker.reid_stats)

    def test_stationary_car_launches_over_checkered_grid(self):
        for x in range(135, 166, 10):
            self.road[76:88, x:x+5] = 255
        neighbors = [(130, 49, self.green), (165, 120, self.red)]
        tracker = self.tracker([(100, 82, self.white), *neighbors], [0])
        for t in range(1, 44):
            x = 100 + 6*max(0, t-25)
            sample, = tracker.update(self.frame((x, 82, self.white), *neighbors), t)
            if x < 125 or x > 180:
                self.assertTrue(sample.observed)
                self.assertAlmostEqual(sample.point[0], x, delta=2)

    def test_side_by_side_keeps_selection_order_with_or_without_a_second_id(self):
        for indices in ([0], [1, 0]):
            with self.subTest(indices=indices):
                def cars(t):
                    x = 80 + 6*t
                    separation = 18 if 4 <= t <= 20 else 24
                    return [(x, 85, self.white), (x+separation, 85, self.green), (110, 136, self.red)]

                tracker = self.tracker(cars(0), indices)
                for t in range(1, 26):
                    samples = tracker.update(self.frame(*cars(t)), t)
                    self.assertEqual(len(samples), len(indices))
                    for row, i in zip(samples, indices):
                        self.assertTrue(row.observed, (t, row))
                        self.assertAlmostEqual(row.point[0], cars(t)[i][0], delta=2)
                self.assertGreater(tracker.low_matches, 0)
                self.assertEqual(tracker.high_matches + tracker.low_matches, 25*len(indices))

    def test_one_visible_body_cannot_supply_two_observations(self):
        tracker = self.tracker([(90, 80, self.white), (130, 80, self.white),
                                (150, 130, self.red)], [0, 1])
        for t in (1, 2):
            tracker.update(self.frame((90+5*t, 80, self.white), (130-5*t, 80, self.white)), t)
        samples = tracker.update(self.frame((110, 80, self.white)), 3)
        self.assertFalse(any(s.observed for s in samples))
        self.assertFalse(any(s.observed for s in tracker.update(self.road, 4)))
        with self.assertRaises(ValueError):
            tracker.update(self.road, 4)

    def test_touching_cars_keep_their_lanes_across_a_wide_silhouette(self):
        # The longer axis cuts across both cars. Their colors separate the lanes.
        def scene(t):
            image = self.road.copy()
            x = 100 + 4*t
            for y, color in [(77 if t else 75, self.red), (85 if t else 87, self.green)]:
                image[y-4:y+4, x-13:x+13] = color
            image[115:125, 136:154] = self.white
            return image

        for order in ([0, 1], [1, 0], [0]):
            with self.subTest(order=order):
                boxes = [(87, (75, 87)[i]-4, 26, 8) for i in order]
                tracker = TrafficTracker.try_create(scene(0), boxes, self.road, 60.)
                for t in range(1, 6):
                    samples = tracker.update(scene(t), t)
                    for i, row in zip(order, samples):
                        self.assertTrue(row.observed)
                        self.assertEqual(row.point, (100+4*t, (77, 85)[i]))
                if len(order) == 2:
                    self.assertEqual(tracker.reid_stats['views'], [1, 1])

    def test_edge_return_must_begin_at_the_border_and_move_inward(self):
        others = [(100, 60, self.red), (150, 95, self.green)]
        tracker = self.tracker([(35, 95, self.white), *others], [0])
        for t in range(1, 5):
            tracker.update(self.frame((35-7*t, 95, self.white), *others), t)
        for t in range(5, 10):
            row, = tracker.update(self.frame(*others), t)
            self.assertFalse(row.observed)
            self.assertGreaterEqual(row.point[0], 0)
        for t, x in enumerate([12, 16, 6], 10):
            row, = tracker.update(self.frame((x, 127, self.white), *others), t)
            self.assertFalse(row.observed)
        row, = tracker.update(self.frame((14, 127, self.white), *others), 13)
        self.assertEqual(row.state, "reacquired")
        self.assertEqual(row.point, (14., 127.))

    def test_mask_applies_to_both_halves_of_a_split(self):
        tracker = self.tracker([(80, 85, self.white), (104, 85, self.green),
                                (110, 140, self.red)], [0, 1])
        frame = self.frame((83, 85, self.white), (101, 85, self.green))
        first, second = tracker.update(frame, 1, allowed=lambda p: p[0] < 96)
        self.assertTrue(first.observed)
        self.assertFalse(second.observed)
        self.assertEqual(tracker.reid_stats["views"], [1, 1])

    def test_long_interior_gap_needs_distinct_paint_and_two_moving_hits(self):
        for paint in (self.white, self.green):
            with self.subTest(paint=paint):
                tracker = self.tracker([(80, 85, self.white), (130, 95, paint),
                                        (145, 145, self.red)], [0, 1])
                for t in range(1, 18):
                    tracker.update(self.road, t)
                for t in (18, 19):
                    samples = tracker.update(self.frame((260, 82, self.white)), t)
                    self.assertFalse(any(s.observed for s in samples))
                a, b = tracker.update(self.frame((266, 82, self.white)), 20)
                self.assertFalse(b.observed)
                self.assertEqual(a.observed, paint != self.white)
                self.assertEqual(tracker.reid_hits, {0} if paint != self.white else set())

    def test_small_moving_fragment_cannot_reset_a_missing_car(self):
        tracker = self.tracker([(90, 80, self.red), (160, 80, self.green),
                                (125, 140, self.white)], [0, 1])
        tracker.update(self.road, 1)
        for t in (2, 3):
            image = self.road.copy()
            image[77:83, 86+t:95+t] = (90, 90, 154)
            red, _ = tracker.update(image, t)
            self.assertFalse(red.observed)
        red, _ = tracker.update(self.frame((101, 76, self.red)), 4)
        self.assertEqual(red.state, 'reacquired')
        self.assertEqual(red.point, (101., 76.))
        self.assertEqual(tracker.reid_stats['views'], [1, 1])

    def test_familiar_fragment_can_return_even_when_liveries_match(self):
        tracker = self.tracker([(90, 80, self.red), (160, 80, self.red),
                                (125, 140, self.white)], [0, 1])
        tracker.update(self.road, 1)
        image = self.road.copy()
        image[77:83, 86:95] = self.red
        near, far = tracker.update(image, 2)
        self.assertEqual(near.state, 'reacquired')
        self.assertFalse(far.observed)

    def test_displaced_partial_body_does_not_pull_the_center_off_course(self):
        cars = [(90, 80, self.red), (160, 80, self.green), (125, 140, self.white)]
        for offset in (0, 10):
            tracker = self.tracker(cars, [0, 1])
            image = self.road.copy()
            image[78:83, 86+offset:94+offset] = self.red
            red, _ = tracker.update(image, 1)
            self.assertEqual(red.observed, offset == 0)
            red, _ = tracker.update(self.frame(*cars), 2)
            self.assertEqual(red.point, (90., 80.))
