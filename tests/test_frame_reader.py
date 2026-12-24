import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import cv2
import numpy as np

from src.core.frame_reader import median_background, read_frames, tracking_frames


class BackgroundTests(unittest.TestCase):
    def test_median_matches_full_stack_for_short_and_long_ranges(self):
        original = np.random.default_rng(17).integers(0, 256, (9, 143, 67, 3), dtype=np.uint8)
        for count in range(2, 10):
            with self.subTest(count=count):
                images = [frame.copy() for frame in original[:count]]
                actual = median_background(images)
                expected = np.median(original[:count], axis=0).astype(np.uint8)
                self.assertEqual(actual.dtype, expected.dtype)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(images, original[:count])

    def test_changed_frame_size_is_rejected(self):
        frame = np.zeros((64, 128, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            median_background([frame[:32], frame])


class FrameReaderTests(unittest.TestCase):
    def setUp(self):
        camera = patch('src.core.frame_reader.cv2.VideoCapture')
        self.cap = camera.start().return_value
        self.addCleanup(camera.stop)
        self.cancel = Event()
        self.path = Path('video.mp4')

        def read(dst=None):
            if dst is None:
                dst = np.empty((3, 4, 3), np.uint8)
            dst.fill(self.cap.read.call_count)
            return True, dst
        self.cap.read.side_effect = read

    def test_single_frame_seeks_directly_and_always_releases(self):
        from src.web.services.media import read_frame

        self.assertEqual(read_frame(self.path, 80)[0, 0, 0], 1)
        self.cap.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 80)
        self.cap.grab.assert_not_called()
        self.cap.release.assert_called_once()
        self.cap.set.return_value = False
        with self.assertRaisesRegex(ValueError, 'seek'):
            read_frame(self.path, 1)
        self.assertEqual(self.cap.release.call_count, 2)

    def test_background_sampling_skips_near_frames_and_seeks_over_long_gaps(self):
        images = read_frames(self.path, [0, 3, 400])
        self.assertEqual([image[0, 0, 0] for image in images], [1, 2, 3])
        self.assertEqual(self.cap.grab.call_count, 2)
        self.cap.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 400)
        self.cap.release.assert_called_once()

    def test_cancel_during_background_sampling_stops_between_grabs(self):
        def stop():
            self.cancel.set()
            return True

        self.cap.grab.side_effect = stop
        images = read_frames(self.path, [0, 200], self.cancel)
        self.assertEqual(len(images), 1)
        self.cap.grab.assert_called_once()
        self.cap.release.assert_called_once()

    def test_prefetch_alternates_buffers_and_stops_at_last_frame(self):
        slots = []
        with tracking_frames(self.path, 11, 18, self.cancel, prefetch=True) as frames:
            for index, image in frames:
                self.assertEqual(index, 11 + len(slots))
                self.assertTrue(np.all(image == index - 10))
                slots.append(id(image))
        self.assertEqual(len(slots), 8)
        self.assertNotEqual(slots[0], slots[1])
        self.assertEqual(slots, slots[:2] * 4)
        self.cap.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 11)
        self.assertEqual(self.cap.read.call_count, 8)
        self.cap.release.assert_called_once()

    def test_prepare_runs_ahead_in_order_with_own_images(self):
        prepared = lambda image: int(image[0, 0, 0]) * 10
        for prefetch in (True, False):
            with self.subTest(prefetch=prefetch):
                self.cap.read.reset_mock()
                with tracking_frames(self.path, 3, 9, self.cancel, prefetch=prefetch, prepare=prepared) as frames:
                    items = list(frames)
                self.assertEqual([i for i, _, _ in items], list(range(3, 10)))
                # Every image is still its own frame after all frames were read.
                self.assertEqual([int(im[0, 0, 0]) for _, im, _ in items], list(range(1, 8)))
                self.assertEqual([p for _, _, p in items], [10*k for k in range(1, 8)])
                self.assertEqual(self.cap.read.call_count, 7)

    def test_stop_with_prepare_waits_for_reads_in_flight(self):
        with tracking_frames(self.path, 1, 25, self.cancel, prefetch=True, prepare=lambda im: 0) as frames:
            next(frames)
            self.cancel.set()
            self.assertEqual(list(frames), [])
        self.assertLessEqual(self.cap.read.call_count, 5)
        self.cap.release.assert_called_once()

    def test_synchronous_consumer_can_retain_images(self):
        with tracking_frames(self.path, 1, 5, self.cancel, prefetch=False) as frames:
            images = [image for _, image in frames]
        self.assertEqual([im[0, 0, 0] for im in images], [1, 2, 3, 4, 5])

    def test_cancel_during_processing_drains_only_one_read(self):
        with tracking_frames(self.path, 1, 25, self.cancel, prefetch=True) as frames:
            next(frames)
            self.cancel.set()
            self.assertEqual(list(frames), [])
        self.assertEqual(self.cap.read.call_count, 2)
        self.cap.release.assert_called_once()

    def test_failed_prefetch_reports_source_frame_and_releases_video(self):
        self.cap.read.side_effect = [(True, np.zeros((3, 4, 3), np.uint8)), (False, None)]
        with self.assertRaisesRegex(ValueError, 'frame 14'):
            with tracking_frames(self.path, 13, 18, self.cancel, prefetch=True) as frames:
                list(frames)
        self.assertEqual(self.cap.read.call_count, 2)
        self.cap.release.assert_called_once()

    def test_failed_seek_never_reads(self):
        self.cap.set.return_value = False
        with self.assertRaisesRegex(ValueError, 'seek'):
            with tracking_frames(self.path, 25, 30, self.cancel, prefetch=True):
                self.fail('Unexpected decoder')
        self.cap.read.assert_not_called()
        self.cap.release.assert_called_once()

    def test_consumer_error_stops_decoder_before_release(self):
        with self.assertRaisesRegex(RuntimeError, 'tracking error'):
            with tracking_frames(self.path, 5, 14, self.cancel, prefetch=True) as frames:
                next(frames)
                raise RuntimeError('tracking error')
        self.assertEqual(list(frames), [])
        self.assertEqual(self.cap.read.call_count, 2)
        self.cap.release.assert_called_once()
