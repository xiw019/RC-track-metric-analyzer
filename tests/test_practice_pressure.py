"""Exercise the same pressure probe without private footage or a physical camera."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from practice_pressure import compare
from test_live import FPS, make_video


class PressureReplayTests(unittest.TestCase):
    def test_contention_preserves_timing_and_timeout_recovers_the_prefix(self):
        marks = dict(area=[(0, 0), (1279, 0), (1279, 719), (0, 719)],
                     finish=[(640, 60), (640, 215)])
        with TemporaryDirectory() as home:
            path = Path(home) / 'oval.mp4'
            make_video(path, 8)
            control, slow, failed = compare(path, marks, FPS, at=5, delay=.15, paced=False, video=False)
        self.assertEqual(control['frames'], 8 * FPS)
        self.assertGreater(control['evidence']['laps'], 0)
        self.assertEqual(control['evidence'], slow['evidence'])
        self.assertGreaterEqual(slow['max_write_ms'], 100)
        self.assertEqual(failed['reason'], 'interrupted')
        self.assertLess(failed['last_committed_at'], 5)
        self.assertGreater(failed['evidence']['samples'], 0)
