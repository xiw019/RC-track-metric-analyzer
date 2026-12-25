"""Check writer pressure against committed SQLite rows and independent clocks."""
from concurrent.futures import Future
from contextlib import suppress
from datetime import date
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

from pressure_trace import PressureTrace
from practice_journal import read_history
from src.domain.activity import ActivitySession
from src.web.services.activity_catalogue import CatalogueUnavailable
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.practice_writer import Measurements
from src.web.services.recording_store import RecordingStore
import timed_run


class PressureTraceTests(unittest.TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch('pressure_trace.perf_counter', return_value=1.0))
        self.trace = PressureTrace(10)

    def writer(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        workspace = ActivityWorkspace(RecordingStore(root), 'local')
        self.store = PracticeStore(workspace, 'a' * 24)
        workspace.catalogue.save(ActivitySession(self.store.session, 'Practice', date.today()))
        self.store.prepare()
        _, self.key, _ = timed_run.admit(self.store, None, 0)
        return self.trace.writer(workspace.catalogue.path, photo_limit_reached=Event())

    def batch(self, *times, lap=None):
        return Measurements(samples=tuple((self.key, at, 0, 0, 20, 10) for at in times), lap=lap)

    def test_frame_gaps_distinguish_capture_time_from_callback_arrival(self):
        self.trace.frame(0.)
        self.clock.return_value = 1.125
        self.trace.frame(.375)
        self.clock.return_value = 1.625
        self.trace.frame(.5)
        report = self.trace.summary()
        json.dumps(report, allow_nan=False)
        self.assertEqual((report['frames'], report['pts_gaps'], report['arrival_gaps']), (3, 1, 1))
        self.assertEqual((report['max_pts_gap_ms'], report['max_arrival_gap_ms']), (375, 500))
        self.assertEqual([(g['at'], g['pts_ms'], g['arrival_ms']) for g in report['gaps']],
                         [(.5, 125, 500), (.375, 375, 125)])
        self.assertIsNone(report['last_committed_at'])

    def test_report_keeps_only_the_eight_largest_gaps(self):
        for i in range(13):
            self.clock.return_value = 1 + i / 8
            self.trace.frame(i * i / 4)
        report = self.trace.summary()
        self.assertEqual(report['pts_gaps'], 12)
        self.assertEqual([g['at'] for g in report['gaps']], [i * i / 4 for i in range(12, 4, -1)])

    def test_failed_batch_and_lap_only_commit_do_not_advance_sample_time(self):
        writer = self.writer()
        self.trace.frame(0)
        try:
            writer.submit(self.batch(3, 2), wait=True)
            writer.submit(self.batch(lap=(self.key, 1, 5, 2)), wait=True)
            with self.assertRaises(CatalogueUnavailable):
                writer.submit(self.batch(7, lap=(self.key, 1, 7, 2)), wait=True)
        finally:
            with suppress(CatalogueUnavailable):
                writer.close()
        self.trace.frame(.5)
        report = self.trace.summary()
        with self.store.catalogue.transaction() as db:
            at, = db.execute('SELECT MAX(at) FROM positions').fetchone()
        self.assertEqual(at, 3)
        self.assertEqual(report['last_committed_at'], at)
        for stats in (report, report['gaps'][0]):
            self.assertEqual((stats['writes'], stats['failed_writes']), (2, 1))

    def test_third_submit_waits_and_the_gap_records_the_inflight_write(self):
        writer = self.writer()
        entered, release = Event(), Event()
        apply, result = Measurements.apply, Future.result

        def hold_first(batch, db):
            if not entered.is_set():
                entered.set()
                self.assertTrue(release.wait(5))
            return apply(batch, db)

        def unblock(future, *args, **kwargs):
            self.clock.return_value = 1.625
            release.set()
            return result(future, *args, **kwargs)

        self.trace.frame(0)
        try:
            with patch.object(Measurements, 'apply', hold_first):
                writer.submit(self.batch(1), wait=False)
                self.assertTrue(entered.wait(5))
                writer.submit(self.batch(2), wait=False)
                self.clock.return_value = 1.25
                self.trace.frame(.125)
                with patch.object(Future, 'result', unblock):
                    writer.submit(self.batch(3), wait=False)
                self.assertTrue(release.is_set())
        finally:
            release.set()
            writer.close()
        self.clock.return_value = 1.75
        self.trace.frame(.25)
        report = self.trace.summary()
        self.assertEqual((report['pending_peak'], report['writes'], report['last_committed_at']), (2, 3, 3))
        self.assertEqual(report['max_write_ms'], 625)
        self.assertGreaterEqual(report['producer_waits'], 1)
        self.assertEqual((report['producer_wait_ms'], report['max_producer_wait_ms']), (375, 375))
        after, during = report['gaps']
        self.assertEqual((during['pending'], during['max_write_ms']), (2, 250))
        self.assertTrue(during['writing'])
        self.assertEqual((after['writes'], after['producer_wait_ms']), (3, 375))
        self.assertEqual(read_history(self.store)[0]['seen'], 3)
