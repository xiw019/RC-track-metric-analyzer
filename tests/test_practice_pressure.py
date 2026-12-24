"""Exercise the same pressure probe without private footage or a physical camera."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from practice_pressure import compare, exhaustion
from test_live import FPS, make_video


class PressureReplayTests(unittest.TestCase):
    def replay(self, scenario, **options):
        marks = dict(area=[(0, 0), (1279, 0), (1279, 719), (0, 719)],
                     finish=[(640, 60), (640, 215)])
        with TemporaryDirectory() as home:
            path = Path(home) / 'oval.mp4'
            make_video(path, 8)
            return list(scenario(path, marks, FPS, paced=False, video=False, **options))

    def test_page_limit_preserves_the_last_successful_transaction(self):
        control, failed = self.replay(exhaustion, at=2)
        self.assertEqual(failed['sqlite_error'], 'SQLITE_FULL')
        self.assertEqual(failed['evidence'], control['prefix'])
        self.assertGreater(failed['evidence']['samples'], 0)
        self.assertLess(failed['evidence']['samples'], control['evidence']['samples'])

    def test_contention_preserves_timing_and_timeout_recovers_the_prefix(self):
        control, slow, failed = self.replay(compare, at=5, delay=.15)
        self.assertEqual(control['frames'], 8 * FPS)
        self.assertGreater(control['evidence']['laps'], 0)
        self.assertEqual(control['evidence'], slow['evidence'])
        self.assertGreaterEqual(slow['max_write_ms'], 100)
        self.assertEqual(failed['reason'], 'interrupted')
        self.assertLess(failed['last_committed_at'], 5)
        self.assertGreater(failed['evidence']['samples'], 0)
