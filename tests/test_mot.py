import unittest

import numpy as np

from experiments.mot import Detection, MultiObjectTracker


class MultiObjectTrackerTests(unittest.TestCase):
    def test_appearance_preserves_ids_through_crossing_and_occlusion(self):
        tracker = MultiObjectTracker(
            max_missed=3,
            min_hits=1,
            max_distance=4.0,
            appearance_weight=2.0,
            velocity_momentum=0.0,
        )
        red = np.array([1.0, 0.0])
        blue = np.array([0.0, 1.0])

        first = tracker.update(
            [Detection((0, 0), appearance=red), Detection((10, 0), appearance=blue)],
            0,
        )
        red_id = min(first, key=lambda view: view.point[0]).track_id
        blue_id = max(first, key=lambda view: view.point[0]).track_id

        for frame in range(1, 9):
            detections = [Detection((frame, 0), appearance=red)]
            if frame not in (4, 5):
                detections.append(Detection((10 - frame, 0), appearance=blue))
            tracker.update(detections, frame)

        views = {view.track_id: view for view in tracker.views()}
        self.assertAlmostEqual(views[red_id].point[0], 8.0)
        self.assertAlmostEqual(views[blue_id].point[0], 2.0)
        self.assertEqual(views[blue_id].missed, 0)

    def test_track_expires_after_missed_budget(self):
        tracker = MultiObjectTracker(max_missed=2, min_hits=1, max_distance=5.0)
        track_id = tracker.update([Detection((1, 1))], 0)[0].track_id
        tracker.update([], 1)
        tracker.update([], 2)
        self.assertIn(track_id, {view.track_id for view in tracker.views()})
        tracker.update([], 3)
        self.assertNotIn(track_id, {view.track_id for view in tracker.views()})
        self.assertIn(track_id, tracker.all_tracks)

    def test_frame_indices_must_increase(self):
        tracker = MultiObjectTracker()
        tracker.update([], 4)
        with self.assertRaises(ValueError):
            tracker.update([], 4)


if __name__ == "__main__":
    unittest.main()
