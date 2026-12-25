"""Exercise live calibration, cancellation and safe loss with no physical camera."""

from pathlib import Path
from threading import Event
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.live.continuous import Continuous
from src.live.devices import CameraDevice
from src.core.grid_detection import detect_grid
from src.live.session import LiveSession
from src.live.track import Plane, TrackMap, scan_track
from test_grid_detection import camera, floor


def scene():
    frame = np.full((720, 1280, 3), 60, np.uint8)
    for x in range(100, 1200, 100):
        cv2.line(frame, (x, 50), (x, 680), (200, 200, 200), 10)
    return frame


def metric(frame):
    corners = np.float64([[0, 0], [12, 0], [12, 7], [0, 7]])
    plane = Plane(np.diag([.01, .01, 1.]), None, corners)
    return TrackMap(frame, plane, SimpleNamespace(outer=corners))


class LiveTrackTests(unittest.TestCase):
    def test_real_grid_does_not_imply_a_drivable_area(self):
        frame, _ = camera(floor())
        track = scan_track([frame], Event())
        self.assertIsNotNone(track)
        self.assertEqual(track.area, [])
        self.assertTrue(track.check.matches(frame))
        self.assertIsNone(scan_track([np.zeros_like(frame)], Event()))

    def test_a_failed_search_moves_to_the_latest_picture_before_the_slow_pattern(self):
        frame, _ = camera(floor())
        grid = detect_grid(frame)
        for shown, expected in ((2, [(0, False), (1, False), (2, False)]),
                                (9, [(0, False), (1, False), (2, False), (3, False), (3, True)])):
            with self.subTest(shown=shown):
                session = self.session('all')
                views = [np.full_like(frame, 40 * (n + 1)) for n in range(6)]
                session._arrived(1, .1, views[0])
                searched = []

                def search(image, *, dotted, cancel):
                    view = round(image.mean() / 40) - 1
                    searched.append((view, dotted))
                    session._arrived(view + 2, .1 * (view + 2), views[view + 1])
                    return grid if dotted or view == shown else None
                with (patch('src.live.track.detect_grid', side_effect=search),
                      patch('src.live.track.detect_limits', return_value=None),
                      patch('src.live.track.ViewCheck')):
                    session.detect_track()
                    session._scan.join(5)
                self.assertEqual(searched, expected)

    def test_projection_and_guard_allow_moving_cars_and_short_occlusions(self):
        frame = scene()
        track = metric(frame)
        self.assertEqual(len(track.area), 4)
        self.assertLessEqual(track.width, 800)
        data = track.describe(dict(finish=[[100, 100], [200, 100]],
                                   cars=[dict(id=7, position=dict(observed=True, bbox=[90, 90, 20, 20]))],
                                   choices=[dict(token='candidate', bbox=[190, 90, 20, 20])]))
        a, b = data['finish']
        self.assertEqual(data['positions'], {'7': a, 'candidate': b})
        self.assertAlmostEqual(b[0] - a[0], data['ppm'], delta=.02)
        blank = np.zeros_like(frame)
        for t in (0, .1, .5):
            self.assertFalse(track.check.lost(t, blank))
        cv2.rectangle(frame, (200, 20), (250, 70), (0, 0, 255), -1)
        self.assertFalse(track.check.lost(1., frame))
        moved = np.roll(frame, 35, axis=1)
        self.assertFalse(track.check.lost(1.5, moved))
        self.assertFalse(track.check.lost(2., moved))
        self.assertTrue(track.check.lost(2.5, moved))

    def session(self, scope='all', setup=None):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(LiveSession, '_receive'))
        store = Mock(scope=scope, run=SimpleNamespace(id='run', name='Morning'))
        session = LiveSession(folder, 'session', setup or {}, device=CameraDevice('Test', '@test'),
                              practice=Continuous(store, 'data'), finish_scope='session:session')
        self.addCleanup(session.stop)
        session._arrived(0, 0, scene())
        return session

    def test_confirmed_finish_is_scoped_to_matching_camera_view_and_session(self):
        setup = dict(scope='session:session', anchors=metric(scene()).check.anchors(),
                     finish=[[100, 100], [200, 100]])
        for scope in ('all', 'selected'):
            session = self.session(scope, setup)
            with patch('src.live.session.scan_track', return_value=metric(scene())):
                session.detect_track()
                session._scan.join(2)
            self.assertTrue(session.status()['tracking'])
            self.assertEqual(session.practice.selected_only, scope == 'selected')
        legacy = dict(setup, session='session')
        del legacy['scope']
        for other in (dict(setup, scope='session:other'), legacy, dict(setup, anchors=[[1, 2]])):
            session = self.session('all', other)
            with patch('src.live.session.scan_track', return_value=metric(scene())):
                session.detect_track()
                session._scan.join(2)
            status = session.status()
            self.assertFalse(status['tracking'])
            with self.assertRaises(ValueError):
                session.set_marks(status['area'], setup['finish'], begin=True)
            session.set_marks(status['area'], setup['finish'], track_id=status['track']['id'], begin=True)
            self.assertTrue(session.status()['tracking'])

    def test_reuse_waits_for_area_and_a_fresh_view_after_loss(self):
        session = self.session('all')
        first = metric(scene())
        with patch('src.live.session.scan_track', return_value=first):
            session.detect_track()
            session._scan.join(2)
        line = [[100, 100], [200, 100]]
        session.set_marks(first.area, line, track_id=first.id, begin=True)
        with session._change:
            session._invalidate_map()
        self.assertEqual(session.status()['finish'], [])
        self.assertFalse(session.status()['tracking'])
        next_view = metric(scene())
        next_view.area = []
        with patch('src.live.session.scan_track', return_value=next_view):
            session.detect_track()
            session._scan.join(2)
        self.assertEqual(session.status()['finish'], line)
        self.assertFalse(session.status()['tracking'])
        session.set_marks(first.area, line, track_id=next_view.id, begin=True)
        self.assertTrue(session.status()['tracking'])

    def test_shift_holds_admission_and_preserves_frame_alignment(self):
        session = self.session('all')
        track = metric(scene())
        with patch('src.live.session.scan_track', return_value=track):
            session.detect_track()
            session._scan.join(2)
        session.set_marks(track.area, [[100, 100], [200, 100]], track_id=track.id, begin=True)
        session._arrived(1, .1, scene())
        engine = session.practice.engine
        car = dict(id=5, stint='s', count=0, current=None, speed=None, position=dict(bbox=[1, 2, 3, 4], observed=True))
        with patch.object(engine, 'step', return_value=[car]) as step:
            session._arrived(2, .15, scene())
            self.assertEqual(session.preview(1, 1)[3], ((5, True, 1, 2, 3, 4),))
            session._arrived(3, .25, np.zeros_like(scene()))
            session._arrived(4, .45, np.zeros_like(scene()))
            self.assertEqual(step.call_count, 1)
            self.assertFalse(session.preview(1, 3)[3])
            session._arrived(5, .8, scene())
            self.assertEqual(step.call_count, 2)
            self.assertTrue(session.status()['tracking'])

    def test_loss_closes_timing_and_rejects_stale_map(self):
        session = self.session('selected')
        with patch('src.live.session.scan_track', return_value=metric(scene())):
            session.detect_track()
            session._scan.join(2)
        status = session.status()
        key = status['track']['id']
        self.assertTrue(session.track_image(key))
        session.set_marks(status['area'], [[100, 100], [200, 100]], track_id=key)
        session.arm()
        self.assertTrue(session.status()['selected_only'])
        with self.assertRaises(ValueError):
            session.detect_track()
        session._arrived(1, .1, scene())
        engine = session.practice.engine
        with patch.object(engine, 'close') as close:
            for index in range(2, 5):
                session._arrived(index, index * .6, np.zeros_like(scene()))
            close.assert_called_once_with('track_lost')
        status = session.status()
        self.assertFalse(status['tracking'])
        self.assertEqual(status['track']['state'], 'lost')
        self.assertEqual(status['finish'], [])
        self.assertIsNone(session.track_image(key))
        with self.assertRaises(ValueError):
            session.arm()

    def test_scan_cannot_replace_new_connection_or_hold_preview_lock(self):
        session = self.session()
        entered, release = Event(), Event()

        def scan(pictures, cancel):
            entered.set()
            release.wait(2)
            return metric(next(pictures))

        with patch('src.live.session.scan_track', side_effect=scan):
            session.detect_track()
            self.assertTrue(entered.wait(1))
            with self.assertRaises(ValueError):
                session.detect_track()
            session._arrived(1, .1, scene())
            self.assertEqual(session.preview(1, 0)[1], 1)
            with session._change:
                session._invalidate_map()
            release.set()
            session._scan.join(2)
        self.assertEqual(session.status()['track']['state'], 'lost')
        with patch('src.live.session.scan_track', return_value=None):
            session.detect_track()
            session._scan.join(2)
        self.assertEqual(session.status()['track']['state'], 'missing')
        session.set_marks([[0, 0], [500, 0], [500, 500]], [])
        self.assertNotIn('track', session.status())
