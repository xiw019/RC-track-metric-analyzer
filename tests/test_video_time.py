import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2

from src.core import video_time


class EditListCapture:
    """A phone MOV as OpenCV sees it: 60 frames per second on a 1/600 s tick,
    reported as 818 frames at 57.87, and a frame seek that lands too late."""
    frames, reported_count, reported_fps = 240, 818, 57.87

    def __init__(self, path):
        self.next = 0
        self.grabbed = -1

    def isOpened(self):
        return True

    def release(self):
        pass

    @staticmethod
    def stamp(index):
        return round(index / 60 * 600) / 600

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return self.reported_count
        if prop == cv2.CAP_PROP_FPS:
            return self.reported_fps
        if prop == cv2.CAP_PROP_POS_MSEC:
            return 1000 * self.stamp(max(self.grabbed, 0))
        return 0

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.next = round(value * 60 / self.reported_fps)
        elif prop == cv2.CAP_PROP_POS_MSEC:
            # Like a key frame seek: at or before the requested time.
            self.next = max(0, int(value / 1000 * 60) - 7)
        return True

    def grab(self):
        if self.next >= self.frames:
            return False
        self.grabbed, self.next = self.next, self.next + 1
        return True


class VideoTimeTests(unittest.TestCase):
    def setUp(self):
        video_time._scan.cache_clear()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'phone.mov'
        self.path.write_bytes(b'x')

    def test_wrong_metadata_gives_the_decoded_count_and_rate(self):
        with mock.patch.object(video_time.cv2, 'VideoCapture', EditListCapture):
            clock = video_time.timeline(self.path)
        self.assertEqual(clock.frames, 240)
        self.assertAlmostEqual(clock.fps, 60, delta=.05)

    def test_seek_gives_the_frame_of_a_sequential_read(self):
        with mock.patch.object(video_time.cv2, 'VideoCapture', EditListCapture):
            cap = EditListCapture(self.path)
            for index in (0, 1, 2, 9, 100, 239):
                with self.subTest(index=index):
                    self.assertTrue(video_time.seek(cap, self.path, index))
                    self.assertEqual(cap.next, index)
            self.assertFalse(video_time.seek(cap, self.path, 240))

    def test_correct_metadata_is_used_without_a_scan(self):
        class Good(EditListCapture):
            reported_count, reported_fps = 240, 60.

        with mock.patch.object(video_time.cv2, 'VideoCapture', Good):
            clock = video_time.timeline(self.path)
        self.assertIsNone(clock.times)
        self.assertEqual((clock.frames, clock.fps), (240, 60.))

    def test_a_missing_file_keeps_the_frame_seek(self):
        cap = mock.Mock()
        cap.set.return_value = True
        self.assertTrue(video_time.seek(cap, self.path.with_name('none.mp4'), 12))
        cap.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 12)


if __name__ == '__main__':
    unittest.main()
