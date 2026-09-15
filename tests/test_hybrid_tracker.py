import unittest

import numpy as np

from src.core.hybrid_tracker import MotionCandidate, select_reacquisition_candidate


def descriptor(index: int) -> np.ndarray:
    value = np.zeros(4, dtype=np.float64)
    value[index] = 1.0
    return value


class ReacquisitionSelectionTests(unittest.TestCase):
    def test_appearance_can_recover_a_car_that_turns_behind_prediction(self):
        selected_appearance = descriptor(0)
        target = MotionCandidate(
            point=(648.0, 610.0),
            bbox=(627.0, 594.0, 44.0, 33.0),
            area=852.0,
            appearance=selected_appearance,
        )
        forward_distractor = MotionCandidate(
            point=(504.0, 623.0),
            bbox=(497.0, 615.0, 15.0, 19.0),
            area=156.0,
            appearance=descriptor(1),
        )

        result = select_reacquisition_candidate(
            [forward_distractor, target],
            predicted=(605.0, 632.0),
            velocity=(-25.0, -2.0),
            radius=200.0,
            appearance=selected_appearance,
        )

        self.assertIs(result, target)

    def test_low_similarity_candidate_behind_motion_is_rejected(self):
        result = select_reacquisition_candidate(
            [
                MotionCandidate(
                    point=(40.0, 0.0),
                    bbox=(35.0, -5.0, 10.0, 10.0),
                    area=100.0,
                    appearance=descriptor(1),
                )
            ],
            predicted=(0.0, 0.0),
            velocity=(-10.0, 0.0),
            radius=100.0,
            appearance=descriptor(0),
        )

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
