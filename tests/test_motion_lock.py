import unittest
import cv2
import numpy as np

from src.core.motion_lock import MotionLock


class MotionLockTests(unittest.TestCase):
    def setUp(self):
        self.road = np.full((240, 480, 3), 52, dtype=np.uint8)
        cv2.line(self.road, (40, 30), (420, 30), (220, 220, 220), 5)
        self.box = (418, 100, 34, 20)

    def frame(self, *centres):
        img = self.road.copy()
        for x,y in centres:
            cv2.rectangle(img, (x-9, y-4), (x+9, y+4), (190, 190, 190), -1)
        return img

    def make(self):
        tracker = MotionLock.try_create(self.frame((435,110)), self.box, self.road, 30)
        self.assertIsNotNone(tracker)
        return tracker

    def test_exit_and_reentry_need_consecutive_observations(self):
        tracker = self.make()
        for i in range(1,4):
            self.assertTrue(tracker.update(self.frame((435+12*i,110)),i).observed)
        for i in range(4,20):
            # Out-of-frame vehicle and a moving bright distractor in the interior.
            s = tracker.update(self.frame((180+6*i,75)),i)
            self.assertFalse(s.observed)
            self.assertTrue(0 <= s.point[0] < 480)
            self.assertIsNone(tracker.confirmed)
        self.assertEqual(s.state,'lost')
        self.assertFalse(tracker.update(self.frame((472,207)),20).observed)
        next_hit = tracker.update(self.frame((455,207)),21)
        self.assertTrue(next_hit.observed)
        self.assertEqual(tracker.confirmed.frame_idx,20)
        self.assertEqual(tracker.confirmed.state,'reacquired')
        self.assertAlmostEqual(next_hit.point[0],455,delta=2)

    def test_stationary_rail_and_one_flash_do_not_fill_the_gap(self):
        tracker = self.make()
        for i in range(1,16):
            image = self.frame((30,210)) if i==12 else self.frame()
            self.assertFalse(tracker.update(image,i).observed)
            self.assertIsNone(tracker.confirmed)

    def test_no_high_contrast_target_uses_previous_tracker(self):
        self.assertIsNone(MotionLock.try_create(self.road,self.box,self.road,30))
        blue = self.road.copy()
        cv2.rectangle(blue,(425,105),(445,115),(40,200,40),-1)
        self.assertIsNone(MotionLock.try_create(blue,self.box,self.road,30))

    def test_turn_can_reverse_motion(self):
        tracker=self.make()
        path=[(445,110),(454,114),(458,122),(454,132),(445,135),(432,136)]
        for t,point in enumerate(path,1):
            s=tracker.update(self.frame(point),t)
            self.assertTrue(s.observed)
            self.assertAlmostEqual(s.point[0],point[0],delta=4)
