import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.core.rf_recovery import ort_detector


class ONNXDetectorTests(unittest.TestCase):
    def test_bgr_to_normalized_rgb(self):
        patch_bgr = np.full((192, 192, 3), (20, 160, 255), np.uint8)
        pixels = ort_detector._pixels(patch_bgr)
        self.assertEqual(pixels.shape, (1, 3, 512, 512))
        self.assertEqual(pixels.dtype, np.float32)
        self.assertTrue(pixels.flags.c_contiguous)
        np.testing.assert_allclose(pixels[0, :, 120, 120],
                                   [(1-.485)/.229, (160/255-.456)/.224, (20/255-.406)/.225],
                                   atol=1.e-6)

    def test_crop_coordinates_and_motion_gate(self):
        runtime = MagicMock()
        runtime.InferenceSession.return_value.run.return_value = (
            np.array([[.5, .5, .125, .0625]], np.float32), np.array([.9], np.float32))
        frame = np.zeros((300, 440, 3), np.uint8)
        gray = np.zeros(frame.shape[:2], np.uint8)
        gray[144:156, 238:262] = 255
        ort_detector.load_detector.cache_clear()
        self.addCleanup(ort_detector.load_detector.cache_clear)
        with patch.dict(sys.modules, onnxruntime=runtime), patch.object(ort_detector, "available", return_value=True):
            predict = ort_detector.load_detector()
            candidate = predict(frame, (250, 150, 1), gray, [np.zeros_like(gray)])
            self.assertEqual(candidate["bbox"], [238., 144., 24., 12.])
            self.assertIsNone(predict(frame, (250, 150, 1), gray, [gray]))
            self.assertIsNone(predict(frame, (250, 150, 11), gray, [np.zeros_like(gray)]))
            self.assertEqual(runtime.InferenceSession.call_args.kwargs["providers"], ["CPUExecutionProvider"])

    def test_find_retains_two_cars_in_one_crop_but_recovery_returns_one(self):
        runtime = MagicMock()
        runtime.InferenceSession.return_value.run.return_value = (
            np.array([[.5, .5, .125, .0625], [.7, .5, .125, .0625]], np.float32),
            np.array([.97, .95], np.float32))
        frame = np.zeros((300, 440, 3), np.uint8)
        gray = np.zeros(frame.shape[:2], np.uint8)
        gray[144:156, 238:262] = 255
        gray[144:156, 276:300] = 200
        ort_detector.load_detector.cache_clear()
        self.addCleanup(ort_detector.load_detector.cache_clear)
        with patch.dict(sys.modules, onnxruntime=runtime), patch.object(ort_detector, "available", return_value=True):
            predict = ort_detector.load_detector()
            args = frame, (250, 150, 9), gray, [np.zeros_like(gray)]
            cars = predict(*args, multiple=True)
            self.assertEqual(len(cars), 2)
            self.assertEqual(predict(*args), cars[0])
            self.assertAlmostEqual(cars[1]["x"], 288.4, places=3)


if __name__ == "__main__":
    unittest.main()
