"""Live timing without a drawn line: when a line is chosen, that it stays, and that the driver's line wins."""

from datetime import date
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.analysis.metrics import floor_points
from src.analysis.timing import CONTINUOUS, LIVE, measured_finish, session_laps
from src.domain.activity import ActivitySession
from src.domain.practice import Observation
from src.live.continuous import Continuous
from src.live.session import LiveSession
from src.live.track import on_camera
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore
from src.web.services.run_results import run_metrics
from test_live_track import metric, scene
from test_session_laps import driven, one_straight, stadium

FPS = 20
AREA = [(0, 0), (1280, 0), (1280, 720), (0, 720)]
VIEW = dict(id='view', width=1280, height=720, area=AREA, finish=[], default=False)
LOOP = 600 + 100 * math.pi     # one_straight
OVAL = 480 + 80 * math.pi      # stadium
IMAGE = np.zeros((720, 1280, 3), np.uint8)


class StartLineTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ws = ActivityWorkspace(RecordingStore(root), 'local')
        self.key = 'a' * 24
        self.ws.catalogue.save(ActivitySession(self.key, 'Oval', date(2026, 12, 24)))
        self.store = PracticeStore(self.ws, self.key)
        self.store.prepare()
        self.store.begin_run('all')
        self.live = Continuous(self.store, 'data')
        self.addCleanup(self.live.disconnect, 'stopped')

    def drive(self, rows, start=0.):
        for row in rows:
            seen = [Observation(tuple(row['bbox']))] if row['observed'] else []
            with patch('src.live.continuous.Discovery.detect', return_value=seen):
                self.live.frame(start + row['frame'] / FPS, IMAGE, b'')

    def metrics(self):
        self.store.flush()
        return run_metrics(self.ws, self.key, self.store.run.id, service=None)[1]

    def times(self):
        return [lap['duration'] for lap in self.metrics()['laps']]

    def assert_same_line(self, live, recorded, atol):
        """The same entry and direction. The Live line is longer, because later passes are unknown."""
        (ax, ay), (bx, by) = recorded
        length = math.dist((ax, ay), (bx, by))
        along = []
        for x, y in live:
            along.append(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / length)
            self.assertLess(abs((x - ax) * (by - ay) - (y - ay) * (bx - ax)) / length, atol)
        self.assertTrue(along[0] < 0 and along[1] > length, along)

    def recorded(self, rows, world=None):
        path = [(row['frame'], (row['x'], row['y']), 10, world(row) if world else None) for row in rows]
        return measured_finish(path, gap=CONTINUOUS * FPS)['line']

    def test_a_line_is_chosen_after_one_circuit_and_the_laps_before_it_count(self):
        # The second start lies in the middle of the straight, so the first pass shows only a part of it.
        for lead, ready in ((.55, 1.7), (.2, 2.3)):
            with self.subTest(lead=lead):
                self.setUp()
                rows = driven(one_straight, LOOP, (200,) * 5, lead=lead)
                self.live.arm(AREA, [], VIEW)
                chosen = None
                for row in rows:
                    self.drive([row])
                    if chosen is None and self.live.marks[1]:
                        chosen = row['frame'] / 200
                        line = self.live.marks[1]
                        self.assertEqual(len(self.times()), 1)
                    elif chosen is None and row['frame'] % 20 == 19:
                        state = self.metrics()
                        self.assertEqual((state['finish'], state['laps']), (dict(placed=False, default=False), []))
                self.assertTrue(1 < chosen < ready, chosen)
                # The line does not move again, and it is the line of a recording of the same drive.
                self.assertIs(self.live.marks[1], line)
                self.assert_same_line(line, self.recorded(rows), 3)
                laps = session_laps(rows, FPS, self.recorded(rows), world=False)
                self.assertEqual(len(self.times()), len(laps))
                for duration in self.times():
                    self.assertAlmostEqual(duration, 10, delta=.01)
                self.assertEqual(self.metrics()['finish'], dict(placed=True, default=True))
                car, = self.live.board
                self.assertEqual((car['count'], car['best']), (len(self.times()), min(self.times())))

    def test_two_equal_straights_give_the_same_laps_from_either(self):
        rows = driven(stadium, OVAL, (160,) * 4, lead=.3)
        self.live.arm(AREA, [], VIEW)
        self.drive(rows)
        self.assertTrue(self.live.default)
        times = self.times()
        self.assertGreaterEqual(len(times), 2)
        for duration in times:
            self.assertAlmostEqual(duration, 8, delta=.01)

    def test_a_recognized_track_chooses_on_the_floor_like_a_recording(self):
        matrix = cv2.getPerspectiveTransform(np.float32([[40, 180], [360, 180], [460, 320], [0, 320]]),
                                             np.float32([[0, 0], [600, 0], [600, 400], [0, 400]]))
        view = dict(VIEW, matrix=matrix.tolist(), lens=None, ppm=50.)
        rows = driven(one_straight, LOOP, (200,) * 3, lead=.55)
        self.live.arm(AREA, [], view)
        self.drive(rows)
        floor = self.recorded(rows, lambda row: (floor_points([(row['x'], row['y'])], matrix)[0] / 50).tolist())
        self.assert_same_line(self.live.marks[1], on_camera(floor, view), 3)
        self.assert_same_line(self.store.projection['finish'], np.float64(floor) * 50, 6)

    def test_the_line_of_the_driver_replaces_the_default_and_measures_the_run_again(self):
        rows = driven(one_straight, LOOP, (200, 220, 210, 200), lead=.55)
        self.live.arm(AREA, [], VIEW)
        self.drive(rows[:560])
        self.assertTrue(self.live.default)
        with self.assertRaises(ValueError):
            self.live.draw([(-50, -50), (-10, -50)])
        drawn = [(300, 280), (300, 320)]
        self.live.draw(drawn)
        self.drive(rows[560:])
        self.assertEqual((self.live.marks[1], self.live.default), (drawn, False))
        self.assertEqual(self.metrics()['finish'], dict(placed=True, default=False))
        expected = [lap.lap_time for lap in session_laps(rows, FPS, drawn, world=False, policy=None)]
        self.assertEqual(len(expected), 3)
        np.testing.assert_allclose(self.times(), expected, atol=1e-6)
        self.assertEqual(self.metrics()['cars'][0]['best'], min(self.times()))
        with self.assertRaises(ValueError):
            self.live.draw(drawn)

    def test_a_drawn_line_before_any_choice_wins(self):
        rows = driven(one_straight, LOOP, (200, 200, 200), lead=.55)
        self.live.arm(AREA, [], VIEW)
        self.drive(rows[:100])
        self.live.draw([(300, 280), (300, 320)])
        self.drive(rows[100:])
        self.assertFalse(self.live.default)
        self.assertEqual(len(self.times()), 2)

    def test_a_gap_and_a_recovered_run_keep_the_line(self):
        rows = driven(one_straight, LOOP, (200, 200, 200), lead=.55)
        self.live.arm(AREA, [], VIEW)
        self.drive(rows)
        line, before = self.live.marks[1], self.times()
        self.drive(rows, start=60.)
        self.assertIs(self.live.marks[1], line)
        self.assertTrue(self.live.default)
        self.assertEqual(self.times()[:len(before)], before)
        self.assertGreater(len(self.times()), len(before))
        # The application stopped without ending the Run.
        PracticeStore(self.ws, self.key).prepare()
        state = self.metrics()
        self.assertFalse(state['open'])
        self.assertEqual(state['finish'], dict(placed=True, default=True))
        self.assertEqual(len(state['laps']), len(self.times()))

    def test_no_circuit_gives_no_line_and_no_laps(self):
        there = driven(one_straight, LOOP, (200,), lead=.55)[:150]
        back = [dict(row, frame=150 + i) for i, row in enumerate(there[::-1])]
        # A detector gap in every circuit also leaves nothing that Live could time.
        gaps = [dict(row, observed=row['frame'] % 200 > 12)
                for row in driven(one_straight, LOOP, (200, 200, 200), lead=.55)]
        for rows in (there + back, gaps):
            self.setUp()
            self.live.arm(AREA, [], VIEW)
            self.drive(rows)
            self.assertIsNone(self.live.marks[1])
            state = self.metrics()
            self.assertEqual((state['finish'], state['laps']), (dict(placed=False, default=False), []))
            self.assertTrue(state['cars'])

    def test_a_resumed_car_never_times_a_lap_across_its_absence(self):
        rows = driven(one_straight, LOOP, (200,) * 3)
        stint, _ = self.store.admit(0.)
        for row in rows:
            if row['frame'] == 300:
                self.store.resume(stint, row['frame'] / FPS, None)
            self.store.sample(stint, row['frame'] / FPS, row['bbox'])
        _, laps = self.store.retime([(200, 280), (200, 320)], None)[stint]
        whole = session_laps(rows, FPS, [(200, 280), (200, 320)], world=False)
        # The return is inside the second lap. Only the other lap remains.
        self.assertEqual((len(whole), [round(lap.duration, 6) for lap in laps]), (2, [round(whole[0].lap_time, 6)]))


class SessionTests(unittest.TestCase):
    def session(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(LiveSession, '_receive'))
        ws = ActivityWorkspace(RecordingStore(folder), 'local')
        ws.catalogue.save(ActivitySession('a' * 24, 'Oval', date(2026, 12, 24)))
        store = PracticeStore(ws, 'a' * 24)
        store.prepare()
        store.begin_run('all')
        session = LiveSession(folder / 'live', 'a' * 24, {}, practice=Continuous(store, 'data'))
        self.addCleanup(session.stop)
        return session

    def scan(self, session):
        with patch('src.live.session.scan_track', return_value=metric(scene())):
            session.detect_track()
            session._scan.join(3)

    def drive(self, session, rows, start):
        for row in rows:
            with patch('src.live.continuous.Discovery.detect', return_value=[Observation(tuple(row['bbox']))]):
                session._arrived(1 + row['frame'], start + row['frame'] / FPS, scene())

    def test_status_reconnection_and_the_driver_line(self):
        session = self.session()
        session._arrived(0, 0., scene())
        self.scan(session)
        session.arm()
        status = session.status()
        self.assertEqual((status['tracking'], status['finish'], status['finish_default']), (True, [], False))
        rows = driven(one_straight, LOOP, (200, 200), lead=.55)
        self.drive(session, rows, .1)
        status = session.status()
        line = status['finish']
        self.assertEqual((len(line), status['finish_default']), (2, True))
        self.assertEqual(len(status['track']['finish']), 2)

        # The same Run and view after a lost connection.
        with session._change:
            session._finish_connection(SimpleNamespace())
        session.practice.disconnect('disconnected')
        self.assertFalse(session.status()['finish_default'])
        session._arrived(0, 0., scene())
        self.scan(session)
        status = session.status()
        self.assertEqual((status['tracking'], status['finish'], status['finish_default']), (True, line, True))

        area, key, drawn = status['area'], status['track']['id'], [(300, 200), (300, 340)]
        with self.assertRaises(ValueError):
            session.set_marks(area[:3], drawn, track_id=key, begin=True)
        with self.assertRaises(ValueError):
            session.set_marks(area, [], track_id=key)
        saved = session.set_marks(area, drawn, track_id=key, begin=True)
        self.assertEqual((saved['finish'], 'default' in saved), (drawn, False))
        self.drive(session, rows[:2], .1)
        status = session.status()
        self.assertEqual((status['finish'], status['finish_default']), (drawn, False))
        with self.assertRaises(ValueError):
            session.set_marks(area, drawn, track_id=key, begin=True)


if __name__ == '__main__':
    unittest.main()
