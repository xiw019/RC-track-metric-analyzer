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
    def test_overhead_finish_round_trip_with_perspective_and_lens(self):
        track = metric(scene())
        track.matrix = np.array([[.55, .02, 2], [-.05, .61, 4], [.0001, .00003, 1]])
        track.lens = dict(K=[[860, 0, 640], [0, 860, 360], [0, 0, 1]],
                          D=[-.12, .02, .001, 0, 0])
        points = [[300, 200], [810, 580]]
        np.testing.assert_allclose(track.finish_pixels(track.project(points)), points, atol=.04)

    def test_real_grid_does_not_imply_a_drivable_area(self):
        frame, _ = camera(floor())
        track = scan_track(frame, Event())
        self.assertIsNotNone(track)
        self.assertEqual(track.area, [])
        self.assertTrue(track.check.matches(frame))
        self.assertIsNone(scan_track(np.zeros_like(frame), Event()))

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

    def session(self, scope=None, setup=None):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(LiveSession, '_receive'))
        store = Mock(scope=scope, run=SimpleNamespace(id='run', name='Morning'))
        session = LiveSession(folder, 'session', setup or {}, device=CameraDevice('Test', '@test'),
                              practice=Continuous(store, 'data'))
        self.addCleanup(session.stop)
        session._arrived(0, 0, scene())
        return session

    def test_confirmed_finish_is_scoped_to_matching_camera_view_and_session(self):
        setup = dict(session='session', anchors=metric(scene()).check.anchors(),
                     finish=[[100, 100], [200, 100]])
        for scope in ('all', 'selected'):
            session = self.session(scope, setup)
            with patch('src.live.session.scan_track', return_value=metric(scene())):
                session.detect_track()
                session._scan.join(2)
            self.assertTrue(session.status()['tracking'])
            self.assertEqual(session.practice.selected_only, scope == 'selected')
        for other in (dict(setup, session='other'), dict(setup, anchors=[[1, 2]])):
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

    def test_new_barrier_near_saved_line_prevents_automatic_reuse(self):
        session = self.session('all')
        first = metric(scene())
        with patch('src.live.session.scan_track', return_value=first):
            session.detect_track()
            session._scan.join(2)
        line = [[300, 300], [400, 300]]
        session.set_marks(first.area, line, track_id=first.id, begin=True)
        with session._change:
            session._invalidate_map()
        frame = scene()
        cv2.line(frame, (270, 300), (430, 300), (200, 200, 200), 14)
        session._arrived(1, .5, frame)
        with patch('src.live.session.scan_track', return_value=metric(frame)):
            session.detect_track()
            session._scan.join(2)
        self.assertEqual(session.status()['track']['state'], 'ready')
        self.assertFalse(session.status()['tracking'])
        self.assertFalse(session.status()['finish'])

    def test_phase_separates_initial_setup_from_recovery(self):
        session = self.session('all')
        self.assertEqual(session.status()['phase'], 'preview')
        track = metric(scene())
        with patch('src.live.session.scan_track', return_value=track):
            session.detect_track()
            session._scan.join(2)
        self.assertEqual(session.status()['phase'], 'finish')
        self.assertFalse(session.status()['has_timed'])
        session.set_marks(track.area, [[100, 100], [200, 100]], track_id=track.id, begin=True)
        self.assertEqual(session.status()['phase'], 'warming')
        for i in range(1, 12):
            session._arrived(i, i/10, scene())
        self.assertEqual(session.status()['phase'], 'waiting')
        for i, phase in enumerate(('obscured', 'obscured', 'lost')):
            session._arrived(12+i, 1.4+i*.6, np.zeros_like(scene()))
            self.assertEqual(session.status()['phase'], phase)
            self.assertTrue(session.status()['has_timed'])
        session._frames.clear()
        self.assertEqual(session.status()['phase'], 'reconnecting')
        session.practice.failed = True
        self.assertEqual(session.status()['phase'], 'interrupted')

    def test_shift_holds_admission_and_preserves_frame_alignment(self):
        session = self.session('all')
        track = metric(scene())
        with patch('src.live.session.scan_track', return_value=track):
            session.detect_track()
            session._scan.join(2)
        session.set_marks(track.area, [[100, 100], [200, 100]], track_id=track.id, begin=True)
        session._arrived(1, .1, scene())
        engine = session.practice.engine
        car = dict(id=5, position=dict(bbox=[1, 2, 3, 4], observed=True))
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
        session = self.session()
        with patch('src.live.session.scan_track', return_value=metric(scene())):
            session.detect_track()
            session._scan.join(2)
        status = session.status()
        key = status['track']['id']
        self.assertTrue(session.track_image(key))
        session.set_marks(status['area'], [[100, 100], [200, 100]])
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

        def scan(frame, cancel):
            entered.set()
            release.wait(2)
            return metric(frame)

        with patch('src.live.session.scan_track', side_effect=scan):
            session.detect_track()
            self.assertTrue(entered.wait(1))
            with self.assertRaises(ValueError):
                session.detect_track()
            session._arrived(1, .1, scene())
            self.assertEqual(session.picture(1, 0)[1], 1)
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
