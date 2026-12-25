"""Live timing status against a temporary catalogue, without a camera or listener."""
from datetime import date
import math
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from practice_journal import read_history
from src.domain.activity import ActivitySession
from src.domain.practice import Observation
from src.live.continuous import Continuous
from src.live.devices import CameraDevice
from src.live.discovery import Discovery
from src.live.session import LiveSession
from src.web.services import practice_archive
from src.web.services.activity_catalogue import CatalogueUnavailable
from src.web.services.practice_writer import Measurements
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore
import timed_run

IMAGE = np.zeros((160, 320, 3), np.uint8)


class TimingHealthTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        workspace = ActivityWorkspace(RecordingStore(self.root), 'local')
        self.key = 'a' * 24
        workspace.catalogue.save(ActivitySession(self.key, 'Practice', date.today()))
        self.store = PracticeStore(workspace, self.key)
        self.store.prepare()
        self.auto = Continuous(self.store, 'data')
        self.detect = self.enterContext(patch.object(Discovery, 'detect', return_value=[]))

    def open_camera(self, *, manual=False):
        # A capture reserves its Run before the camera opens.
        if not manual and not self.store.run:
            self.store.begin_run('all')
        with patch.object(LiveSession, '_receive'):
            live = LiveSession(self.root / 'live', self.key, {}, device=CameraDevice('Test', 'fake'),
                               practice=None if manual else self.auto)
        self.addCleanup(live.stop)
        return live

    def arm(self):
        if not self.store.run:
            self.store.begin_run('all')
        self.auto.arm([(0, 0), (320, 0), (320, 160), (0, 160)], [(145, 0), (145, 100)])
        self.addCleanup(self.auto.disconnect, 'stopped')

    def frame(self, at, observations=()):
        self.detect.return_value = observations
        self.auto.frame(at, IMAGE, b'')

    def drive(self, start=0):
        for i in range(151):
            if i == 46 and self.auto.selected_only:
                self.auto.engine.choices.choose(self.auto.engine.choices.visible[0]['token'])
            angle = math.pi * i / 30
            box = (135 + 65 * math.sin(angle), 85 - 55 * math.cos(angle), 20, 16)
            self.frame(start + i / 30, [Observation(box, (.9, .1))])
        car, = self.auto.board
        self.assertEqual(car['count'], 1)
        return car['id']

    def test_save_time_follows_commit_not_enqueue_or_empty_flush(self):
        live = self.open_camera()
        _, stint, _ = timed_run.admit(self.store, None, 0)
        self.assertIsNone(live.status()['timing_health']['saved_at'])
        applied, release = Event(), Event()
        apply = Measurements.apply

        def pause_before_commit(batch, db):
            result = apply(batch, db)
            applied.set()
            if not release.wait(5):
                raise TimeoutError()
            return result

        with patch('time.time', return_value=1700000000.) as wall:
            self.store.sample(stint, 1, (5, 5, 20, 12))
            self.store.flush()
            self.assertEqual(live.status()['timing_health']['saved_at'], wall.return_value)
            self.store.start_stream()
            self.addCleanup(self.store.stop_stream)
            wall.return_value += 1
            with patch.object(Measurements, 'apply', pause_before_commit):
                self.store.sample(stint, 2, (10, 5, 20, 12))
                self.store.flush(wait=False)
                try:
                    self.assertTrue(applied.wait(3))
                    self.assertEqual(live.status()['timing_health']['saved_at'], 1700000000.)
                    wall.return_value += 1
                finally:
                    release.set()
                self.store.flush()
            self.assertEqual(read_history(self.store)[0]['seen'], 2)
            self.assertEqual(live.status()['timing_health']['saved_at'], 1700000002.)
            wall.return_value += 1
            self.store.flush()
            self.assertEqual(live.status()['timing_health']['saved_at'], 1700000002.)

    def test_photo_rejected_by_a_zero_limit_does_not_report_a_timing_save(self):
        practice_archive.save(self.store.catalogue, 0, 0)
        live = self.open_camera()
        _, stint, _ = timed_run.admit(self.store, None, 0)
        jpeg = cv2.imencode('.jpg', IMAGE)[1].tobytes()
        for queued in (False, True):
            with self.subTest(queued=queued):
                if queued:
                    self.store.start_stream()
                    self.addCleanup(self.store.stop_stream)
                self.store.capture_photo(stint, jpeg, 0)
                self.store.flush()
                self.assertTrue(self.store.photo_limit_reached)
                self.assertEqual(practice_archive.read(self.store.catalogue)['count'], 0)
                self.assertIsNone(live.status()['timing_health']['saved_at'])

    def test_disk_probe_is_cached_outside_frame_processing_and_session_lock(self):
        live = self.open_camera()

        def probe(path):
            self.assertFalse(live._change._is_owned())
            self.assertEqual(Path(path), self.store.catalogue.path.parent)
            return SimpleNamespace(free=123456)

        with patch('shutil.disk_usage', side_effect=probe) as disk, \
                patch('time.monotonic', return_value=100.) as clock:
            live._arrived(0, 0., IMAGE)
            disk.assert_not_called()
            self.assertEqual(live.status()['timing_health']['free_bytes'], 123456)
            clock.return_value += 4
            self.assertEqual(live.status()['timing_health']['free_bytes'], 123456)
            disk.assert_called_once()
            disk.side_effect = OSError('unavailable')
            clock.return_value += 2
            self.assertIsNone(live.status()['timing_health']['free_bytes'])
            self.assertIsNone(live.status()['timing_health']['free_bytes'])
            self.assertEqual(disk.call_count, 2)

    def test_processing_rate_and_delay_reset_when_automatic_input_disconnects(self):
        live = self.open_camera()
        with patch('time.monotonic') as clock:
            for i in range(5):
                clock.return_value = 100 + i / 20
                live._arrived(i, i / 30, IMAGE)
            clock.return_value += .25
            status = live.status()
            self.assertEqual((status['processed_fps'], status['delay']), (20, .25))
            with live._change:
                live._finish_connection(self.root / 'unused.mp4')
            self.assertNotIn('delay', live.status())
            live._arrived(0, 0., IMAGE)
            self.assertNotIn('processed_fps', live.status())

    def test_manual_capture_has_no_automatic_health(self):
        live = self.open_camera(manual=True)
        for i in range(5):
            live._arrived(i, i / 30, IMAGE)
        self.assertTrue({'timing_health', 'delay', 'processed_fps', 'identifying'}.isdisjoint(live.status()))

    def test_identifying_counts_only_visible_confirmed_returns_before_review(self):
        live = self.open_camera()
        self.arm()

        def box(x):
            return Observation((x, 30, 18, 10), (.5,) + (0.,) * 8 + (.5, 0.), (.24, .02))

        def arrive(i, *cars):
            self.detect.return_value = cars
            live._arrived(i, i / 10, IMAGE)
            return live.status()

        # Two identical cars leave at 4.9 s. One returns at 6.2 s and briefly disappears.
        for i in range(50):
            arrive(i, box(i * 4), box(100 + i * 4))
        for i in range(62, 76):
            status = arrive(i) if i == 74 else arrive(i, box(25 + (i - 62) * 4))
            if i < 72 or i == 74:
                self.assertNotIn('identifying', status)
                self.assertEqual(self.auto.identifying, 0)
            else:
                self.assertIs(type(status['identifying']), int)
                self.assertEqual(status['identifying'], 1)
                self.assertEqual(self.auto.identifying, 1)
                self.assertEqual(status['cars'], [])

        with patch('time.monotonic', return_value=live._clock[-1] + 1.1):
            self.assertNotIn('identifying', live.status())
        for source, flag in ((live, '_retrying_camera'), (live, '_stopping'), (self.auto, 'failed')):
            with patch.object(source, flag, True):
                self.assertNotIn('identifying', live.status())
        self.auto.frame(7.55, IMAGE, b'', obscured=True)
        self.assertNotIn('identifying', live.status())
        self.assertEqual(self.auto.identifying, 0)
        for i in range(76, 83):
            status = arrive(i, box(25 + (i - 62) * 4))
        self.assertNotIn('identifying', status)
        car, = status['cars']
        self.assertEqual((car['id'], car['review'], car['count']), (3, True, 0))

    def test_recent_exits_are_bounded_and_survive_a_gap_and_disconnect(self):
        live = self.open_camera()
        self.arm()
        for n in range(4):
            start = n * 27
            self.assertEqual(self.drive(start), n + 1)
            stint, = self.auto.engine.stints.values()
            stint.review = n == 2
            for elapsed in range(6, 27):
                self.frame(start + elapsed)
        expected = [dict(id=i, count=1, review=i == 3) for i in (4, 3, 2)]
        self.assertEqual(live.status()['timing_health']['exits'], expected)
        self.drive(108)
        self.frame(114)
        self.frame(115)
        self.frame(116)
        self.assertEqual(live.status()['timing_health']['exits'], expected)
        self.drive(121)
        self.auto.disconnect('disconnected')
        self.assertEqual([r['reason'] for r in read_history(self.store)][-2:], ['gap', 'disconnected'])
        self.assertEqual(live.status()['timing_health']['exits'], expected)

    def test_selected_car_exits_only_after_its_stint_closes(self):
        self.store.begin_run('selected')
        live = self.open_camera()
        self.arm()
        vehicle = self.drive()
        self.frame(6)
        self.assertEqual(live.status()['timing_health']['exits'], [])
        self.frame(7.1)
        self.assertEqual(live.status()['timing_health']['exits'], [dict(id=vehicle, count=1, review=False)])

    def test_failed_close_cannot_publish_an_exit_or_advance_the_save_time(self):
        live = self.open_camera()
        self.arm()
        self.drive()
        self.store.flush()
        saved = live.status()['timing_health']['saved_at']
        for at in range(6, 25):
            self.frame(at)
        # A Run keeps one capture clock across connections. Continue it from the frames driven above.
        live._elapsed = 25.1
        with patch.object(Measurements, 'apply', side_effect=OSError('write failed')):
            with self.assertRaises(CatalogueUnavailable):
                live._arrived(0, 25.1, IMAGE)
        status = live.status()
        self.assertTrue(status['timing_failed'])
        self.assertEqual(status['timing_health']['exits'], [])
        self.assertEqual(status['timing_health']['saved_at'], saved)
        self.assertIsNone(read_history(self.store)[0]['reason'])
        with self.assertRaises(CatalogueUnavailable):
            self.auto.disconnect('disconnected')
