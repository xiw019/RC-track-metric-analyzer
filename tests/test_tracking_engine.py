"""Integration boundaries for the Windows and web tracking pipeline."""
from pathlib import Path
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from src.core.refinement import review_gaps
from src.core.rf_recovery.verify import promote, kalman_forecast


def observation(frame, x, seen=True):
    return dict(frame=frame, x=x, y=20, observed=seen,
                state="tracked" if seen else "lost", bbox=[x-8,15,16,10])


def bracket():
    gap = observation(1, 200, False)
    gap["recovery"] = dict(x=8, y=20, bbox=[0,15,16,10], score=.89)
    return [dict(samples=[observation(0,4), gap, observation(2,12)])]


class DetectionTest(TestCase):
    def test_confirm_bracketed_detection_only(self):
        cars = bracket()
        self.assertEqual(promote(cars), 1)
        row = cars[0]["samples"][1]
        self.assertEqual((row["state"], row["original_state"], row["x"], row["observed"]),
                         ("rf-confirmed", "lost", 8, True))
        self.assertEqual(promote(cars), 0)
        for case in ("far", "weak", "corrected", "open", "prefix"):
            with self.subTest(case=case):
                cars = bracket()
                rows = cars[0]["samples"]
                if case == "far":
                    rows[1]["recovery"]["x"] = 55
                if case == "weak":
                    rows[1]["recovery"]["score"] = .52
                if case == "corrected":
                    rows[2]["state"] = case
                if case == "open":
                    rows.pop()
                self.assertEqual(promote(cars, 2 if case == "prefix" else 0), 0)
                self.assertFalse(rows[1]["observed"])

    def test_kalman_motion_prior_is_not_a_measurement(self):
        history = [(i, 4*i+5, 18) for i in range(5)]
        x, y, steps = kalman_forecast(history, 7)
        self.assertAlmostEqual(x, 33, delta=1)
        self.assertAlmostEqual(y, 18, delta=.01)
        self.assertEqual(steps,3)
        self.assertEqual(len(history),5)

    def test_gpu_failure_retries_on_cpu_before_publishing(self):
        devices = []
        def scan(path, result, cancel, report, *, device, **other):
            devices.append(device)
            if device == "cuda":
                raise RuntimeError("simulated CUDA failure")
            result["recovery"] = {"device":device}
        result = {"cars":bracket()}
        with patch("src.core.refinement.resolve_device", return_value="cuda"), \
                patch("src.core.refinement.recover", side_effect=scan), \
                self.assertLogs(level="WARNING"):
            review_gaps(Path("stub"), result, Event(), lambda *_:None,
                        device="auto",rf_detr=True,bidirectional=False)
        self.assertEqual(devices, ["cuda", "cpu"])
        self.assertEqual(result["recovery"], dict(device="cpu", fallback=True, requested="auto"))

    def test_bidirectional_pass_preserves_prefix(self):
        result = {"cars":bracket()}
        def check(path, part, cancel, report, **kwargs):
            self.assertEqual([r["frame"] for r in part["cars"][0]["samples"]],[2])
            part["bidirectional"] = dict(accepted=0)
        with patch("src.core.refinement.refine", side_effect=check):
            review_gaps(Path("stub"), result, Event(), lambda *_:None, start_at=2,
                        device="cpu",rf_detr=False,bidirectional=True)
        self.assertEqual(result["bidirectional"]["accepted"],0)
        self.assertEqual(len(result["cars"][0]["samples"]),3)
