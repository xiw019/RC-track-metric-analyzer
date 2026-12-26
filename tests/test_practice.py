"""Continuous timing with private temporary libraries and synthetic frames."""

from datetime import date
from itertools import permutations, product
from pathlib import Path
import json
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from practice_journal import assign_stint, read_history
from src.analysis.metrics import car_summary, vehicle_summaries
from src.domain.activity import ActivitySession
from src.domain.livery import AppearanceMemory, ReturnConfidence
from src.analysis.timing import LIVE, Clock, Crossing
from src.domain.practice import MAX_CARS, Attendance, Observation, Track, resolve_returns
from src.live.practice import Practice, now_rows, returning_vehicle
from src.web.services.vehicle_library import VehicleLibrary
from src.web.services.activity_catalogue import CatalogueUnavailable, Conflict, NotFound
from src.web.services.practice_writer import Measurements
from src.live.discovery import Discovery
from src.live.clips import Clips
from src.live.continuous import Continuous
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore
from src.web.services.run_analysis import RunAnalysis, lap_trace
from src.web.services.run_results import run_metrics
import timed_run


def _shell(x, y, dark, width=34, height=20):
    palette = (0.,) * 9 + (1. - dark, dark)
    box = (x - width / 2, y - height / 2, width, height)
    return Observation(box, palette, (-.05, .09), (1. - dark, 1. - dark))


def _approach(first=5, darkness=.62, separation=120):
    for i in range(14):
        boxes = [_shell(12 * i, 100, darkness)]
        if i >= first:
            y = 100 + min(separation, 16 + 26 * (13 - i))
            boxes.append(_shell(12 * i, y, .14, 46, 25))
        yield i / 10, boxes


class PracticeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ws = ActivityWorkspace(RecordingStore(self.root))
        self.key = 'a' * 24
        self.ws.catalogue.save(ActivitySession(self.key, 'Thursday', date.today()))
        self.store = PracticeStore(self.ws, self.key)
        self.store.prepare()
        self.store.begin_run('all')

    def test_a_floor_scale_adds_speed_and_distance_that_a_new_line_keeps(self):
        # 100 px is one metre. The car drives a circle of 1.2 m radius in 2 s.
        self.store.projection = dict(id='view', ppm=100., matrix=np.eye(3).tolist(), lens=None)
        engine = Practice(self.store, [(640, 0), (640, 300)])
        for i in range(240):
            angle = np.pi * i / 30
            board = engine.step(i / 30, [Observation((630 + 120 * np.sin(angle), 350 - 120 * np.cos(angle), 20, 20))])
        speed = 1.2 * np.pi * 3.6
        now, = now_rows(board, self.store.projection)
        self.assertAlmostEqual(now['speed'], speed, delta=.1)
        # The centripetal acceleration of the circle, v²/r.
        g = 1.2 * np.pi**2 / 9.80665
        self.assertAlmostEqual(now['g_lat'], g, delta=.02)
        self.assertAlmostEqual(now['g_long'], 0, delta=.02)
        engine.place([(640, 400), (640, 700)])
        engine.close('stopped')
        car, = read_history(self.store)
        self.assertGreaterEqual(car['summary']['laps'], 2)
        self.assertAlmostEqual(car['summary']['peak_speed'], speed, delta=.1)
        self.assertAlmostEqual(car['summary']['average_speed'], speed, delta=.1)
        # The distance covers the saved positions, which start at admission.
        with self.store.catalogue.transaction() as db:
            first, last = db.execute('SELECT min(at), max(at) FROM positions').fetchone()
        self.assertAlmostEqual(car['summary']['distance'], 1.2 * np.pi * (last - first), delta=.1)
        self.assertAlmostEqual(car['summary']['peak_g'], g, delta=.02)

    def test_live_laps_get_sectors_like_a_recording(self):
        self.store.projection = dict(id='view', ppm=100., matrix=np.eye(3).tolist(), lens=None,
                                     width=1280, height=720, area=[], finish=[])
        engine = Practice(self.store, [(640, 0), (640, 300)])
        # Each lap is a little faster, and uneven capture times must not matter.
        rng, at, turn = np.random.default_rng(1), 0., 0.
        while turn < 7.5:
            step = 1 / 30 + rng.uniform(-.004, .004)
            at, turn = at + step, turn + step / (4 - .1 * int(turn))
            angle = 2 * np.pi * turn
            engine.step(at, [Observation((630 + 120 * np.sin(angle), 350 - 120 * np.cos(angle), 20, 20))])
        engine.close('stopped')

        def saved():
            with self.store.catalogue.transaction() as db:
                laps = [dict(row, sectors=json.loads(row['sectors'])) for row in db.execute(
                    'SELECT number, duration, missed, sectors FROM passages ORDER BY number')]
                return laps, db.execute('SELECT length FROM practice_runs').fetchone()[0]
        laps, length = saved()
        self.assertGreaterEqual(len(laps), 5)
        # Smoothing shortens both ends of the reference, as it does for a recording.
        self.assertAlmostEqual(length, 2 * np.pi * 1.2, delta=.25)
        for lap in laps:
            for sector in lap['sectors']:
                self.assertAlmostEqual(sector, lap['duration'] / 3, delta=.06)
            self.assertEqual(lap['missed'], 0)
        # Another lap compares with the fastest one at equal distances.
        with self.store.catalogue.transaction() as db:
            stint, = db.execute('SELECT id FROM stints').fetchone()
        report = RunAnalysis(self.ws, self.key, self.store.run.id)
        aligned = report.trace(stint, 2)['aligned']
        self.assertAlmostEqual(aligned['time'][-1], laps[1]['duration'], delta=.05)
        self.assertAlmostEqual(aligned['channels']['speed'][100], 2 * np.pi * 1.2 / laps[1]['duration'] * 3.6, delta=.3)
        g = (2 * np.pi / laps[1]['duration'])**2 * 1.2 / 9.80665
        self.assertTrue(all(abs(value - g) < .1 for value in aligned['channels']['lateral']))
        self.assertEqual({len(values) for values in aligned['channels'].values()}, {201})
        self.store.save_map(SimpleNamespace(id='view', circuit=dict(ppm=100.), jpeg=b'overhead'))
        trace = report.trace(stint, 2)
        self.assertEqual((trace['image'], trace['circuit']),
                         (f'/api/practice/{self.key}/runs/{self.store.run.id}/maps/view', dict(ppm=100.)))
        self.assertEqual(report.map('view'), b'overhead')
        with self.assertRaises(NotFound):
            report.map('other')
        self.store.end_run('stopped')
        laps, length = saved()
        car, = read_history(self.store)
        # Smoothing shortens both ends of the reference, as it does for a recording.
        self.assertAlmostEqual(length, 2 * np.pi * 1.2, delta=.25)
        self.assertAlmostEqual(car['summary']['ideal'], sum(map(min, zip(*(lap['sectors'] for lap in laps)))))
        self.assertLessEqual(car['summary']['ideal'], car['summary']['best'] + 1e-6)
        self.assertAlmostEqual(car['summary']['observed'], 1, delta=.01)

    def test_sectors_of_two_live_runs_give_no_common_ideal_lap(self):
        def row(run, sectors):
            lap = dict(at=6., duration=sum(sectors), sectors=sectors)
            return dict(id=run, vehicle_id='car', run=run, laps=[lap], summary=car_summary([lap['duration']]))
        together, = vehicle_summaries([row('one', [1., 2., 3.]), dict(row('one', [2., 1., 3.]), id='two')])
        self.assertEqual(together['ideal'], 5)
        apart, = vehicle_summaries([row('one', [1., 2., 3.]), row('two', [2., 1., 3.])])
        self.assertIsNone(apart['ideal'])

    def test_a_lone_car_hidden_for_a_moment_keeps_its_stint(self):
        # In 1.2 s the car covers a fifth of the 6 s lap, beyond the search radius at its last position.
        def drive(change=False, ahead=0.):
            engine = Practice(self.store, [(640, 0), (640, 300)])
            for i in range(780):
                if 480 <= i < 516:
                    engine.step(i / 30, [])
                    continue
                angle = np.pi / 3 * (i / 30 + (ahead if i >= 516 else 0))
                blue = change and i >= 516
                palette = (0., 0., 0., .8, 0., 0., 0., 0., 0., .2, 0.) if blue else (.8,) + (0.,) * 8 + (.2, 0.)
                chroma = (-.4, .4) if blue else (.4, -.1)
                board = engine.step(i / 30, [Observation(
                    (630 + 180 * np.sin(angle), 350 - 180 * np.cos(angle), 20, 20), palette, chroma)])
            engine.close('stopped')
            return board
        drive()
        row, = read_history(self.store)
        self.assertEqual([track['method'] for track in row['tracks']], ['new', 'resume'])
        # The lap in which the car was hidden has no time.
        self.assertTrue(all(abs(lap['duration'] - 6) < .05 for lap in row['laps']))
        drive(change=True)
        self.assertEqual(len(read_history(self.store)), 3)
        # The same paint half a lap further on is another car.
        drive(ahead=3.)
        self.assertEqual(len(read_history(self.store)), 5)

    def test_manual_view_supports_paths_without_inventing_speed(self):
        data = lap_trace([(1, 90, 20), (1.1, 96, 23)], 1,
                         dict(id='manual', width=1280, height=720, area=[], finish=[]))
        self.assertEqual(data['view'], 'manual')
        self.assertEqual(data['points'][1], [.1, None, 96., 23., False])

    def test_explicit_run_survives_empty_intervals_and_scopes_laps(self):
        self.store.end_run('stopped')
        self.store = PracticeStore(self.ws, self.key)
        self.store.begin_run('all', 'Morning')
        run = self.store.run.id
        report = RunAnalysis(self.ws, self.key, run)

        def metrics(session=self.key):
            return run_metrics(self.ws, session, run, source='live', service=None)[1]

        self.assertEqual(metrics()['cars'], [])
        with self.assertRaises(Conflict):
            PracticeStore(self.ws, self.key).begin_run('selected')
        self.store.projection = dict(id='first', ppm=10, width=100, height=60,
                                     matrix=np.eye(3).tolist(), lens=None, area=[], finish=[])
        stint, _ = self.store.admit(1)
        self.store.sample(stint, 1, (1, 2, 4, 4))
        self.store.sample(stint, 1.1, (2, 2, 4, 4))
        self.store.flush(lap=(stint, 1, 1.2, .2))
        self.store.flush(leaving=[stint], reason='idle')
        lap, = metrics()['laps']
        self.assertEqual((lap['id'], lap['duration']), (f'{stint}/1', .2))
        self.store.projection = None
        other, _ = self.store.admit(5)
        self.assertTrue(metrics()['open'])
        self.assertEqual(report.trace(stint, 1)['points'][1][1], 3.6)
        with self.assertRaises(NotFound):
            metrics('b'*24)
        with self.assertRaises(NotFound):
            report.trace(other, 1)
        self.store.end_run('stopped')
        self.assertFalse(metrics()['open'])
        self.assertEqual(len(metrics()['cars']), 2)

    def test_only_clicks_start_clocks_and_write_samples(self):
        engine = Practice(self.store, [(145, 0), (145, 300)], selected_only=True)

        def pair(i):
            return [Observation((60 + 6 * i, y, 20, 10), (.9, .1)) for y in (50, 200)]

        for i in range(16):
            self.assertEqual(engine.step(i / 10, pair(i)), [])
        self.assertEqual(engine.identifying, 0)
        self.assertEqual(read_history(self.store), [])
        first, other = engine.choices.visible
        engine.choices.choose(first['token'])
        with self.assertRaises(ValueError):
            engine.choices.choose(first['token'])
        car, = engine.step(1.6, pair(16))
        self.assertIsNone(car['current'])
        self.assertIsNone(next(iter(engine.stints.values())).gate.start)
        self.assertEqual(engine.choices.visible[0]['token'], other['token'])
        engine.step(1.7, [])
        with self.assertRaises(ValueError):
            engine.choices.choose(other['token'])
        car, = engine.step(1.8, pair(18))
        self.assertTrue(car['position']['observed'])
        engine.step(4., [])
        self.assertFalse(engine.stints)
        for i in range(20):
            self.assertEqual(engine.step(4.1 + i / 10, pair(i)), [])
        engine.close('stopped')
        row, = read_history(self.store)
        self.assertEqual((row['started'], row['seen']), (1.6, 1.8))
        with self.ws.catalogue.transaction() as db:
            self.assertEqual([tuple(r) for r in db.execute('SELECT at,y FROM positions ORDER BY at')],
                             [(1.6, 50), (1.8, 50)])

    def pending_click(self, *, both=False, moving=True):
        engine = Practice(self.store, [(145, 0), (145, 300)], selected_only=True)
        boxes = [_shell(120, 110, .2), _shell(120, 60, .7), _shell(500, 100, .4)]
        tracks = {k: Track(k, 0., 1., box, box.center, (1000., 0.), confirmed=True, signature=box.palette)
                  for k, box in enumerate(boxes, 1)}
        if not moving:
            tracks[1].velocity = (0., 0.)
        engine._selected_step(1., tracks, boxes)
        choices = engine.choices
        token = choices.visible[0]['token']
        choices.choose(token)
        if both:
            choices.choose(choices.visible[2]['token'])
            tracks[3].update(1.03, _shell(530, 100, .4))
        tracks[2].update(1.03, _shell(135, 100, .5, 50, 66))
        observed = [t.observation for t in tracks.values() if t.seen == 1.03]
        engine._selected_step(1.03, tracks, observed)
        with self.assertRaises(ValueError):
            choices.choose(token)
        return engine, tracks

    def test_a_covered_click_starts_only_after_the_same_car_separates(self):
        engine, tracks = self.pending_click(both=True)
        self.assertEqual(set(engine.stints), {3})
        for at in (1.06, 1.09):
            cover = _shell(136, 100, .5, 50, 66)
            tracks[2].update(at, cover)
            engine._selected_step(at, tracks, [cover])
            self.assertEqual(set(engine.stints), {3})
        white = _shell(170, 110, .2)
        tracks[1].update(1.12, white)
        engine._selected_step(1.12, tracks, [white])
        self.assertEqual(set(engine.stints), {1, 3})
        engine.close('stopped')
        with self.ws.catalogue.transaction() as db:
            self.assertEqual([tuple(r) for r in db.execute('SELECT at,x FROM positions ORDER BY at')],
                             [(1.03, 513), (1.12, 153)])

    def test_a_covered_click_cannot_survive_uncertainty_or_restart(self):
        for case in ('expired', 'uncovered', 'new key', 'stationary', 'too close', 'reverse',
                     'uncertain', 'other body', 'two boxes', 'new cover', 'two covers', 'restart'):
            with self.subTest(case=case):
                engine, tracks = self.pending_click(moving=case != 'stationary')
                if case == 'uncovered':
                    engine._selected_step(1.05, tracks, [])
                if case in ('new cover', 'two covers'):
                    cover = _shell(137, 102, .4, 50, 66)
                    tracks[3].update(1.05, cover)
                    boxes = [cover]
                    if case == 'two covers':
                        boxes.append(tracks[2].observation)
                        tracks[2].update(1.05, boxes[-1])
                    engine._selected_step(1.05, tracks, boxes)
                if case == 'restart':
                    engine.close('stopped')
                at = 1.13 if case == 'expired' else 1.08
                x = {'too close': 158, 'reverse': 70}.get(case, 170)
                car = _shell(x, 110, .9 if case == 'other body' else .2)
                tracks[1].update(at, car)
                tracks[1].uncertain = case == 'uncertain'
                if case == 'new key':
                    del tracks[1]
                    tracks[4] = Track(4, 0., at, car, car.center, confirmed=True)
                boxes = [car, _shell(172, 109, .2)] if case == 'two boxes' else [car]
                self.assertFalse(engine._selected_step(at, tracks, boxes))
                engine.close('stopped')
                self.assertFalse(read_history(self.store))

    def test_only_automatic_timing_can_rejoin_after_the_selection_deadline(self):
        lights = HiddenBendTests.lights
        finish = [(145, 0), (145, 700)]
        for selected in (True, False):
            with self.subTest(selected=selected):
                engine = Practice(self.store, finish, selected_only=selected)
                field = HiddenBendTests.field(views={871: lights(300, 240), 876: lights(250, 240)})
                engine.attendance.tracks = field.tracks
                engine.attendance.serial = field.serial
                if selected:
                    engine.choices.update(1156 / 60, engine.attendance.tracks)
                    engine.choices.choose(engine.choices.visible[0]['token'])
                else:
                    engine.candidates[1] = Clock(finish, LIVE)
                first, = engine.step(1156 / 60, [])
                engine.stints[1].gate.start = Crossing(15.)
                engine.step(1275 / 60, [lights(250, 240)])
                board = engine.step(1277 / 60, [lights(244, 240)])
                self.assertEqual([(v['id'], v['current']) for v in board],
                                 [] if selected else [(first['id'], None)])
                engine.close('stopped')
                saved = read_history(self.store)[-1]
                self.assertFalse(saved['laps'])
                self.assertEqual(saved['seen'], (1156 if selected else 1277) / 60)

    def test_selection_never_follows_an_uncertain_or_replaced_track(self):
        engine = Practice(self.store, [(145, 0), (145, 300)], selected_only=True)

        def drive(i):
            return engine.step(i / 10, [Observation((50 + 5*i, y, 20, 10), (.9, .1))
                                        for y in (50, 200)])

        for i in range(15):
            drive(i)
        for option in engine.choices.visible:
            engine.choices.choose(option['token'])
        self.assertEqual(len(drive(15)), 2)
        engine.attendance.tracks[1].uncertain = True
        self.assertEqual(len(drive(16)), 1)
        for i in range(17, 34):
            self.assertEqual(len(drive(i)), 1)
        token = engine.choices.visible[0]['token']
        engine.close('stopped')
        with self.assertRaises(ValueError):
            engine.choices.choose(token)
        self.assertEqual(len(read_history(self.store)), 2)

    def test_interruption_keeps_lap_and_last_commit(self):
        run = self.store.run.id
        stint, vehicle = self.store.admit(1)
        self.store.sample(stint, 1, (1, 2, 3, 4))
        self.store.sample(stint, 1.5, (2, 3, 3, 4))
        self.store.flush(lap=(stint, 1, 1.5, .5))
        self.store.sample(stint, 1.6, (3, 4, 3, 4))
        reopened = PracticeStore(self.ws, self.key)
        PracticeStore.recover_library(self.ws)
        PracticeStore.recover_library(self.ws)
        row, = read_history(reopened)
        self.assertEqual((row['reason'], row['seen'], row['laps'][0]['duration']), ('interrupted', 1.5, .5))
        reopened.begin_run('all')
        _, number = reopened.admit(0)
        self.assertNotEqual(reopened.run.id, run)
        self.assertGreater(number, vehicle)
        self.assertEqual([r.name for r in self.ws.catalogue.get(self.key)[0].runs], ['Run 1', 'Run 2'])

    def test_media_policy_rotation_and_recovery(self):
        run = self.store.run.id
        jpeg = cv2.imencode('.jpg', np.zeros((180, 320, 3), np.uint8))[1].tobytes()
        data = Clips(self.store, 'data')
        clips = Clips(self.store, 'activity')
        for i in range(100):
            data.frame(i / 30, jpeg, run)
            clips.frame(i / 30, jpeg, None)
        self.assertFalse(self.ws.store.listing())
        self.assertFalse(data.lead)
        self.assertLessEqual(len(clips.lead), 61)
        clips.seconds = 2.1
        for i in range(100, 112):
            clips.frame(i / 30, jpeg, run)
        self.assertEqual(clips.saved, 1)
        with patch.object(self.ws, 'attach', side_effect=OSError('restart')):
            with self.assertRaises(OSError):
                clips.close()
        self.store.prepare()
        self.store.prepare()
        saved, = self.ws.catalogue.get(self.key)[0].runs
        self.assertEqual(len(saved.sources), 2)
        self.assertEqual(saved.id, run)
        full = Clips(self.store, 'continuous')
        full.frame(0, jpeg, run)
        full.close()
        self.assertEqual(len(self.ws.store.listing()), 3)
        for file in self.ws.store.listing().values():
            stream = cv2.VideoCapture(str(file))
            try:
                self.assertTrue(stream.read()[0])
            finally:
                stream.release()

    def test_noise_stop_occlusion_and_exit(self):
        scene = Attendance()
        def see(t, x):
            return scene.update(t, [Observation((x, 40, 14, 10))])
        for i in range(14):
            cars = see(i / 10, i * 8)
        car, = cars
        self.assertEqual(see(1.4, 104), [car])
        self.assertEqual(scene.update(2, []), [car])
        self.assertEqual(see(2.1, 106)[0].key, car.key)
        for i in range(22, 300):
            self.assertEqual(see(i / 10, 106)[0].key, car.key)
        self.assertEqual(scene.update(50, []), [])
        for i in range(100):
            self.assertFalse(see(51 + i / 10, 25 + i % 3))

    def test_jumping_noise_and_a_shrinking_box_do_not_start_timing_or_offer_selection(self):
        jump = [(80 + 36 * (i >= 10) + i % 3, 40 + i % 2, 12, 8) for i in range(26)]
        corner = [(80, 30, 62 - 5 * min(i, 10), 42 - 3 * min(i, 10)) for i in range(26)]
        spike = [(80 + dx, 40, 12, 8) for dx in [0] * 6 + [40] + [0] * 3 + [20] * 16]
        for selected in (False, True):
            for name, boxes in (('jump', jump), ('corner', corner), ('spike', spike)):
                with self.subTest(selected=selected, noise=name):
                    before = read_history(self.store)
                    engine = Practice(self.store, [(105, 0), (105, 100)], selected_only=selected)
                    for i, box in enumerate(boxes):
                        self.assertFalse(engine.step(i / 10, [Observation(box)]))
                        if selected:
                            self.assertFalse(engine.choices.visible)
                    self.assertFalse(engine.stints)
                    self.assertEqual(read_history(self.store), before)

    def test_real_motion_preserves_the_first_crossing_even_if_the_car_stops(self):
        # The final point repeats. At 60 fps all the movement fits in 1/12 second.
        paths = {
            'slow': (5, [(0, 0), (4, 0), (8, 0), (12, 0), (16, 0), (19, 0)]),
            'turn': (5, [(0, 0), (6, 0), (12, 0), (15, 4), (15, 9), (15, 14)]),
            'park': (4, [(0, 0), (10, 0), (20, 0)]),
            'brief': (60, [(4 * i, 0) for i in range(6)]),
        }
        for name, (fps, points) in paths.items():
            with self.subTest(path=name):
                engine = Practice(self.store, [(95, 0), (95, 100)])
                confirmed = max(5, fps)  # Six observations and at least one second.
                for i in range(confirmed + 1):
                    x, y = points[min(i, len(points) - 1)]
                    sample = Observation((80 + x, 40 + y, 12, 8))
                    board = engine.step(i / fps, [sample])
                    if i < confirmed:
                        self.assertFalse(board)
                self.assertEqual(len(board), 1)
                first = board[0]
                self.assertAlmostEqual(first['current'], (confirmed - 9 / points[1][0]) / fps)
                for i in range(1, 17):
                    row, = engine.step(confirmed / fps + i / 5, [sample])
                    self.assertEqual(row['id'], first['id'])
                    self.assertAlmostEqual(row['current'], first['current'] + i / 5)
                engine.close('stopped')
                self.assertFalse(read_history(self.store)[-1]['laps'])

    @staticmethod
    def gantry_box(x, y=50, width=48, height=20, tone=(.03, .04)):
        return Observation((x - width / 2, y - height / 2, width, height),
                           (0.,) * 9 + (.8, .2), tone)

    def gantry_pass(self, frame):
        # The visible centre jumps from the tail to the nose under the gantry.
        if frame == 18:
            return self.gantry_box(260, width=34)
        if frame == 19:
            return self.gantry_box(266, width=16, height=12)
        if frame == 20:
            return self.gantry_box(313, width=22, height=16)
        if frame < 20:
            return self.gantry_box(80 + 10 * frame)
        if frame <= 60:
            return self.gantry_box(110 + 10 * frame)
        # Return outside the finite finish, then cross it again in the same direction.
        if frame <= 70:
            return self.gantry_box(710, 50 + 10 * (frame - 60))
        if frame <= 130:
            return self.gantry_box(710 - 10 * (frame - 70), 150)
        if frame <= 140:
            return self.gantry_box(110, 150 - 10 * (frame - 130))
        return self.gantry_box(110 + 10 * (frame - 140))

    def test_shared_box_cannot_start_the_lighter_cars_clock(self):
        # Neither car crossed y=111. Only the merged box moved across the line.
        engine = Practice(self.store, [(0, 111), (260, 111)])
        for at, boxes in _approach():
            engine.step(at, boxes)
        for i in range(1, 12):
            engine.step(1.3 + .02 * i, [_shell(156 + 2 * i, 106, .26, 47, 36)])
        for i in (12, 13):
            x = 156 + 2 * i
            board = engine.step(1.3 + .02 * i, [_shell(x, 94, .62), _shell(x, 125, .14, 46, 25)])
        self.assertEqual(len(board), 2)
        self.assertEqual([r['current'] for r in board], [None, None])
        engine.close('stopped')

    def test_gantry_keeps_each_early_crossing_with_its_own_car(self):
        engine = Practice(self.store, [(243, 0), (243, 100)])
        for frame in range(165):
            cars = [self.gantry_pass(frame - delay) for delay in (0, 9) if frame >= delay]
            board = engine.step(frame / 60, cars[::-1] if frame % 2 else cars)
            if frame == 72:
                clocks = {tuple(row['position']['bbox']): row['current'] for row in board}
        engine.close('stopped')
        rows = read_history(PracticeStore(self.ws, self.key))
        self.assertEqual([r['started'] for r in rows], [0., 9 / 60])
        for row, delay in zip(rows, (0, 9)):
            self.assertAlmostEqual(clocks[self.gantry_pass(72 - delay).box], (72 - delay - 16.3) / 60)
            lap, = row['laps']
            self.assertAlmostEqual(lap['at'], (153.3 + delay) / 60)
            self.assertAlmostEqual(lap['duration'], 137 / 60)

    def test_gantry_painted_nose_beats_a_closer_tail_in_either_order(self):
        for reverse in (False, True):
            field = Attendance()
            for i in range(20):
                box = self.gantry_pass(i) if i < 19 else self.gantry_box(266, width=29, height=21)
                red, tone = (.55, (.25, -.03)) if i < 19 else (.25, (.17, .03))
                field.update(i / 60, [Observation(box.box, (red,) + (0.,) * 8 + (1 - red, 0.), tone)])
            nose = Observation(self.gantry_pass(20).box, (.85,) + (0.,) * 8 + (.15, 0.), (.41, -.04))
            tail = self.gantry_box(274, width=11, height=11, tone=(.13, .05))
            field.update(20 / 60, [tail, nose] if reverse else [nose, tail])
            self.assertIs(field.tracks[1].observation, nose)

    def test_gantry_link_cannot_interpolate_a_passage_across_a_large_step(self):
        # At twice the scale the jump is 94 px in 1/60 s, beyond the clock's limit.
        engine = Practice(self.store, [(578, 0), (578, 200)])
        for i in range(61):
            obs = self.gantry_pass(i)
            large = Observation(tuple(2 * x for x in obs.box), obs.palette, obs.chroma)
            board = engine.step(i / 60, [large])
        engine.close('stopped')
        self.assertEqual(len(board), 1)
        self.assertIsNone(board[0]['current'])
        saved, = read_history(self.store)
        self.assertEqual(saved['started'], 0)
        self.assertFalse(saved['laps'])

    def test_gantry_rejects_unsupported_fragment_jumps(self):
        field = Attendance()
        for i in range(20):
            field.update(i / 60, [self.gantry_pass(i)])
        car, = field.tracks.values()
        self.assertIsNotNone(car.score(20 / 60, self.gantry_pass(20)))
        for name, frame, obs in (
                ('reversed', 20, self.gantry_box(234)),
                ('across', 20, self.gantry_box(266, 90)),
                ('late', 23, self.gantry_box(365)),
                ('other colour', 20, self.gantry_box(313, tone=(.28, .02))),
                ('unknown colour', 20, self.gantry_box(313, tone=None)),
                ('small patch', 20, self.gantry_box(313, width=9, height=9))):
            with self.subTest(case=name):
                self.assertIsNone(car.score(frame / 60, obs))
        car.confirmed = True
        self.assertIsNone(car.score(20 / 60, self.gantry_pass(20)))
        brief = Attendance()
        for i in range(10, 20):
            brief.update(i / 60, [self.gantry_pass(i)])
        self.assertIsNone(brief.tracks[1].score(20 / 60, self.gantry_pass(20)))

    def test_mask_and_simultaneous_admission(self):
        detector = Discovery([(0, 0), (800, 0), (800, 500), (0, 500)])
        scene = Attendance()
        for i in range(60):
            image = np.zeros((720, 1280, 3), np.uint8)
            if i >= 10:
                for y in (100, 200, 600):
                    cv2.circle(image, (10 + 4 * i, y), 9, (0, 0, 255), -1)
            cars = scene.update(i / 30, detector.detect(image))
        self.assertEqual(len(cars), 2)
        self.assertFalse(detector.seed)
        self.assertEqual(len(scene.tracks), 2)

    def test_independent_stints_one_run_and_idle(self):
        import math
        engine = Practice(self.store, [(640, 0), (640, 300)])
        for i in range(900):
            t = i / 30
            angle = math.pi * t
            obs = [Observation((630 + r * math.sin(angle), 350 - r * math.cos(angle), 20, 20))
                   for r in (120, 210) if r == 120 or t < 8]
            board = engine.step(t, obs)
        self.assertEqual(len(board), 1)
        self.assertEqual(len(board[0]['laps']), 8)
        self.assertGreater(board[0]['count'], 8)
        self.assertAlmostEqual(board[0]['best'], 2)
        rows = read_history(self.store)
        active, = [row for row in rows if row['vehicle'] == board[0]['id']]
        departed, = [row for row in rows if row['vehicle'] != board[0]['id']]
        self.assertIsNone(active['reason'])
        self.assertEqual(departed['reason'], 'absent')
        self.assertEqual(active['run'], departed['run'])
        self.assertEqual(len(active['laps']), board[0]['count'])
        # The live reading names the Stint that the stored metrics list, and the lap in progress.
        now, = now_rows(board)
        self.assertEqual((now['car'], now['lap'], now['observed']), (active['id'], board[0]['count'] + 1, True))
        self.assertAlmostEqual(now['elapsed'], board[0]['current'])
        self.assertEqual([now[k] for k in ('speed', 'accel', 'g_long', 'g_lat', 'g_total')], [None] * 5)
        # Each crossing stored the summary that standings and the Run metrics load.
        summary = active['summary']
        self.assertEqual((summary['laps'], summary['last']), (board[0]['count'], active['laps'][-1]['duration']))
        self.assertAlmostEqual(summary['best'], board[0]['best'])
        self.assertAlmostEqual(summary['average'], 2, places=2)
        self.assertGreater(summary['consistency'], 99)
        self.assertEqual(departed['summary']['laps'], len(departed['laps']))
        self.assertEqual(engine.step(51, []), [])
        self.assertFalse(engine.stints)
        engine.close('stopped')
        self.assertTrue(all(row['reason'] == 'absent' for row in read_history(self.store)))

    def test_gate_uses_elapsed_time_and_never_bridges_loss(self):
        gate = Clock([(0, 0), (0, 100)], LIVE)
        for at, x, y in [(0, -5, 50), (.1, 5, 50), (.2, 50, 50), (.3, 50, 150), (.5, -50, 150),
                         (.8, -50, 50), (1, -10, 50)]:
            self.assertIsNone(gate.observe(at, (x, y)))
        lap = gate.observe(1.2, (10, 50))
        self.assertAlmostEqual(lap.at, 1.1)
        self.assertAlmostEqual(lap.duration, 1.05)
        self.assertAlmostEqual(lap.started, .05)
        self.assertFalse(lap.estimated)
        self.assertIsNone(gate.observe(1.3, (-5, 50)))
        self.assertIsNone(gate.observe(3, (10, 50)))
        self.assertIsNone(gate.start)

    def test_identity_requires_unique_evidence_and_corrections_preserve_laps(self):
        plain = ([1., 0], 15)
        paint = ([.55, .45], 16)
        self.assertIsNone(returning_vehicle(plain, [(1, plain)], set()))
        self.assertIsNone(returning_vehicle(paint, [(1, paint), (2, paint)], set()))
        self.assertIsNone(returning_vehicle(paint, [(1, paint)], {1}))
        run, a, car = timed_run.admit(self.store, None, 0, profile=paint)
        _, b, _ = timed_run.admit(self.store, run, 0, profile=plain)
        timed_run.finish(self.store, run, 'absent', lap=(a, 1, 5, 4), leaving=[a, b])
        self.assertEqual(returning_vehicle(paint, self.store.profiles(), set()), car)
        library = VehicleLibrary(self.ws, self.key)
        other = read_history(self.store)[1]['vehicle_id']
        with self.assertRaises(Conflict):
            assign_stint(library, a, other)
        with self.assertRaises(NotFound):
            assign_stint(library, a, 'f' * 24)
        _, c, fresh = timed_run.admit(self.store, None, 0)
        self.store.flush(leaving=[c], reason='stopped')
        target = read_history(self.store)[-1]['vehicle_id']
        assign_stint(library, a, target)
        with self.assertRaises(Conflict):
            assign_stint(library, a, 'new')
        assign_stint(library, a, 'new', 1)
        first = read_history(self.store)[0]
        self.assertGreater(first['vehicle'], fresh)
        self.assertEqual(first['laps'][0]['duration'], 4)
        self.assertIsNone(returning_vehicle(paint, self.store.profiles(), set()))

    def test_checkpoint_during_absence_and_input_clock_reset(self):
        run, stint, _ = timed_run.admit(self.store, None, 500)
        self.store.sample(stint, 500, (1, 2, 3, 4))
        self.store.checkpoint(500)
        self.store.sample(stint, 500.3, (2, 3, 3, 4))
        self.store.checkpoint(501)
        self.assertEqual(read_history(self.store)[0]['seen'], 500.3)
        timed_run.finish(self.store, run, 'gap', leaving=[stint])
        _, second, _ = timed_run.admit(self.store, None, 1)
        self.store.sample(second, 1.1, (1, 2, 3, 4))
        self.store.checkpoint(1.1)
        self.assertEqual(read_history(self.store)[1]['seen'], 1.1)

    def test_video_failure_keeps_observations_and_restarts_after_gap(self):
        practice = Continuous(self.store, 'continuous')
        image = np.zeros((720, 1280, 3), np.uint8)
        practice.arm([(0, 0), (1200, 0), (800, 700)], [(50, 0), (50, 100)])
        with patch.object(self.store, 'reserve', side_effect=OSError('disk')), self.assertLogs('src.live.continuous'):
            practice.frame(1, image, b'')
        self.assertEqual(practice.clips.policy, 'data')
        self.assertTrue(practice.warning)
        with patch.object(practice.detector, 'detect', side_effect=lambda frame: [Observation((i * 6, 10, 10, 10))]):
            for i in range(15):
                practice.frame(1.1 + i / 10, image, b'')
        practice.frame(0, image, b'')
        row, = read_history(self.store)
        self.assertEqual(row['reason'], 'gap')
        self.assertEqual(row['laps'], [])
        self.assertFalse(practice.board)
        practice.disconnect("stopped")

    def test_indistinguishable_contact_cannot_transfer_a_stint(self):
        scene = Attendance()
        for i in range(12):
            scene.update(i / 10, [Observation((i * 5, 30, 10, 10)), Observation((120 - i * 5, 30, 10, 10))])
        cars = scene.update(1.2, [Observation((60, 30, 10, 10))])
        self.assertEqual(len(cars), 2)
        self.assertTrue(all(c.uncertain for c in cars))

    def test_gate_can_arm_during_confirmation_without_publishing_noise(self):
        engine = Practice(self.store, [(100, 10), (100, 80)])
        for i in range(10):
            engine.step(i / 10, [Observation((50 + i * 10, 35, 10, 10))])
        self.assertFalse(read_history(self.store))
        board = engine.step(1, [Observation((150, 35, 10, 10))])
        self.assertAlmostEqual(board[0]['current'], .55)
        self.assertFalse(board[0]['laps'])
        engine.close('stopped')
        self.assertEqual(read_history(self.store)[0]['started'], 0)

    def test_paint_seen_only_at_entry_does_not_override_later_observations(self):
        scene = Attendance()
        for i in range(90):
            red = max(0, min(.8, (26 - i) * .1))
            palette = (red,) + (0.,) * 8 + (1 - red,)
            cars = scene.update(i / 30, [Observation((i * 3, 50, 16, 10), palette)])
        car, = cars
        self.assertEqual(car.key, 1)
        self.assertEqual(car.seen, scene.last)
        self.assertIsNone(car.paint)

    def test_two_returning_liveries_keep_their_stints_when_detection_order_changes(self):
        engine = Practice(self.store, [(320, 0), (320, 100)])

        def box(x, red):
            palette = (red,) + (0.,) * 8 + (1. - red, 0.)
            return Observation((x, 30, 18, 10), palette, (.24, .02))

        for i in range(50):
            board = engine.step(i / 10, [box(i * 10, .4), box(100 + i * 10, .6)])
        memories = {s.vehicle: s.memory for s in engine.stints.values()}
        self.assertTrue(all(len(m.samples(20, 0)) >= 7 for m in memories.values()))
        before = {row['vehicle']: row['id'] for row in read_history(self.store)}
        self.assertEqual(len(before), 2)
        first, second = [row['id'] for row in sorted(board, key=lambda row: row['position']['bbox'][0])]
        self.assertFalse(engine.step(7, []))
        for i in range(12):
            board = engine.step(8 + i / 10, [box(150 + i * 10, .6), box(250 + i * 10, .4)])
        self.assertEqual({row['id']: row['position']['bbox'][0] for row in board},
                         {first: 360, second: 260})
        for stint in engine.stints.values():
            self.assertIs(stint.memory, memories[stint.vehicle])
        engine.close('stopped')
        self.assertFalse(engine.stints)
        rows = read_history(self.store)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(before[row['vehicle']], row['id'])
            self.assertEqual([track['method'] for track in row['tracks']], ['new', 'resume'])
            self.assertFalse(row['laps'])

    def short_field(self, lead, *, second=.6, selected=False, period=4):
        import math

        def pair(at):
            cars = []
            for phase, red in ((0, .4), (lead, second)):
                angle = (at + phase) * 2 * math.pi / period
                box = (630 + 180 * math.sin(angle), 340 - 180 * math.cos(angle), 18, 10)
                palette = (red,) + (0.,) * 8 + (1. - red, 0.)
                cars.append(Observation(box, palette, (.24, .02)))
            return cars

        engine = Practice(self.store, [(640, 0), (640, 300)], selected_only=selected)
        for i in range(100):
            engine.step(i / 10, pair(i / 10))
            if selected and i == 15:
                for option in engine.choices.visible:
                    engine.choices.choose(option['token'])
        engine.step(10.5, [])
        return engine, pair

    def late_pair(self, *, stagger=False, miss_first_vote=False):
        engine, pair = self.short_field(.55)
        engine.step(11.4, pair(11.4)[:1] if stagger else pair(11.4))
        if stagger:
            engine.step(11.45, pair(11.45))
        # Intermittent detections delay the first uninterrupted vote until +1.9s.
        for i in range(1, 20):
            at = 11.4 + i / 10
            missed = i in (10, 12, 14, 16, 18) or (i == 19 and miss_first_vote)
            board = engine.step(at, pair(at)[:1] if missed else pair(at))
        self.assertFalse(board)
        return engine, pair

    def test_third_vote_can_complete_both_returns_at_the_first_deadline_plus_120ms(self):
        for stagger, at in ((False, 13.5), (True, 13.52)):
            with self.subTest(stagger=stagger, at=at):
                engine, pair = self.late_pair(stagger=stagger)
                before = read_history(engine.store)[-2:]
                self.assertFalse(engine.step(13.4, pair(13.4)))
                self.assertEqual(engine.identifying, 2)
                cars = pair(at)
                board = engine.step(at, cars[::-1])
                self.assertEqual(engine.identifying, 0)
                self.assertEqual({r['id']: r['position']['bbox'] for r in board},
                                 {r['vehicle']: car.box for r, car in zip(before, cars)})
                after = read_history(engine.store)[-2:]
                self.assertEqual([(r['id'], r['laps']) for r in after],
                                 [(r['id'], r['laps']) for r in before])
                for row in after:
                    self.assertEqual([t['method'] for t in row['tracks']], ['new', 'resume'])
                engine.close('stopped')

    def test_no_late_claim_after_timeout_missing_partner_or_lost_vote(self):
        for case in ('expired', 'skipped deadline', 'one vote', 'missing', 'interrupted', 'both missing'):
            with self.subTest(case=case):
                expired = case in ('expired', 'skipped deadline')
                engine, pair = self.late_pair(stagger=expired, miss_first_vote=case == 'one vote')
                before = read_history(engine.store)[-2:]
                second = 13.39 if case == 'skipped deadline' else 13.4
                cars = pair(second)
                board = engine.step(second, cars[:1] if case == 'missing' else cars)
                if case in ('one vote', 'missing'):
                    self.assertTrue(board and all(r['review'] for r in board))
                if case == 'interrupted':
                    engine.step(13.44, pair(13.44)[:1])
                if case == 'both missing':
                    engine.step(13.44, [])
                # At +2.13s the later arrival is only 2.08s old. Neither may link.
                at = 13.53 if expired else 13.5
                for _ in range(3):
                    board = engine.step(at, pair(at))
                    at += .1
                self.assertEqual(len(board), 2)
                self.assertTrue(all(r['review'] for r in board))
                self.assertEqual(read_history(engine.store)[-4:-2], before)
                engine.close('stopped')

    def test_completed_lap_during_last_vote_survives_resume_dispute_and_stop(self):
        for outcome in ('resume', 'dispute', 'stop'):
            with self.subTest(outcome=outcome):
                engine, pair = self.short_field(.55, period=2)
                before = read_history(self.store)[-2:]
                # A two-second lap crosses the line at +.03 and +2.03 s.
                def step(i):
                    boxes = pair(1.97 + i / 60)
                    return engine.step(11.5 + i / 60, boxes if i else boxes[:1])

                with patch('src.domain.practice._pair_matches', return_value={}):
                    for i in range(115):
                        step(i)
                for i in range(115, 123):
                    self.assertFalse(step(i))
                if outcome == 'dispute':
                    with patch('src.domain.practice._pair_matches', return_value={}):
                        step(123)
                if outcome == 'resume':
                    for i in range(123, 126):
                        board = step(i)
                    self.assertEqual({r['id'] for r in board}, {r['vehicle'] for r in before})
                engine.close('stopped')
                rows = read_history(PracticeStore(self.ws, self.key))
                saved = rows[-2:] if outcome == 'resume' else rows[-4:]
                self.assertEqual(sum(len(r['laps']) for r in saved), sum(len(r['laps']) for r in before) + 1)
                lap, = [lap for r in saved for lap in r['laps'] if lap['at'] > 11.5]
                self.assertAlmostEqual(lap['duration'], 2., places=4)
                self.assertTrue(all(r['review'] == (outcome != 'resume') for r in saved[-2:]))

    def test_short_paired_returns_keep_their_stints_and_restart_lap_clocks(self):
        # With lead = gap - .12, car 1 reappears 8 px from car 2's stale prediction.
        for gap, lead in ((1.5, .55), (1.75, .55), (1.5, 1.38), (1.75, 1.63)):
            with self.subTest(gap=gap, lead=lead):
                engine, pair = self.short_field(lead)
                before = read_history(self.store)[-2:]
                self.assertEqual([len(r['laps']) for r in before], [2, 1])
                for i in range(13):
                    at = 9.9 + gap + i / 10
                    cars = pair(at)
                    board = engine.step(at, cars[::-1] if i % 2 == 0 else cars)
                    if i == 0:
                        self.assertFalse(any(r['position']['observed'] for r in board))
                        self.assertTrue(all(r['current'] is None for r in board))
                    if i in (10, 11):
                        self.assertFalse(board)
                self.assertEqual({r['id']: r['position']['bbox'] for r in board},
                                 {r['vehicle']: car.box for r, car in zip(before, cars)})
                resumed = read_history(self.store)[-2:]
                for original, current in zip(before, resumed):
                    self.assertEqual((current['id'], current['laps']), (original['id'], original['laps']))
                    self.assertEqual([t['method'] for t in current['tracks']], ['new', 'resume'])
                    self.assertFalse(current['review'])
                for i in range(13, 53):
                    at = 9.9 + gap + i / 10
                    engine.step(at, pair(at))
                engine.close('stopped')
                finished = read_history(self.store)[-2:]
                self.assertGreater(len(finished[0]['laps']), len(before[0]['laps']))
                for row in finished:
                    for lap in row['laps']:
                        self.assertAlmostEqual(lap['duration'], 4., delta=.02)


    def test_near_rival_return_cannot_claim_a_stale_prediction(self):
        for mode in ('solo', 'identical', 'selected'):
            with self.subTest(mode=mode):
                engine, pair = self.short_field(1.38, second=.4 if mode == 'identical' else .6,
                                                selected=mode == 'selected')
                previous = [r['vehicle'] for r in read_history(self.store)[-2:]]
                self.assertEqual(len(previous), 2)
                for i in range(13):
                    at = 11.4 + i / 10
                    cars = pair(at)
                    board = engine.step(at, cars[:1] if mode == 'solo' else cars)
                    observed = {r['id']: r['position']['bbox'] for r in board if r['position']['observed']}
                    if mode == 'selected':
                        self.assertFalse(observed)
                    elif mode == 'solo' and i == 12:
                        self.assertEqual(observed, {previous[0]: cars[0].box})
                    else:
                        self.assertTrue(observed.keys().isdisjoint(previous))
                if mode == 'selected':
                    self.assertEqual(len(engine.choices.visible), 2)
                engine.close('stopped')

    @staticmethod
    def orange(x, y, *, small=False):
        w, h, red, markings = (16, 4, .71, (.32, .4)) if small else (28, 9, .78, (.47, .7))
        return Observation((x - w / 2, y - h / 2, w, h), (red,) + (0.,) * 8 + (1. - red, 0.),
                           (.31, -.02), markings)

    def orange_field(self, *, together=True, selected=False):
        import math

        engine = Practice(self.store, [(335, 220), (335, 330)], selected_only=selected)
        for i in range(-310, 1):
            angle = i * math.pi / 60
            body = self.orange(304 + 160 * math.sin(angle), 428 - 160 * math.cos(angle))
            samples = [body]
            if i == 0 and together:
                samples.append(self.orange(328, 277, small=True))
            board = engine.step((310 + i) / 60, samples)
            if i == -245 and selected:
                engine.choices.choose(engine.choices.visible[0]['token'])
        row, = board
        self.assertEqual(row['position']['bbox'], body.box)
        self.assertIsNotNone(row['current'])
        self.assertEqual(row['count'], 1)
        return engine, row

    def test_smaller_covisible_tip_cannot_finish_a_missing_cars_lap(self):
        from itertools import product

        motions = [(8, 0, 0), (8, 1, 0), (4, 0, 0), (4, 1, 0), (0, 0, 0), (8, 0, 4)]
        for selected, (step, delay, pause) in product((False, True), motions):
            with self.subTest(selected=selected, step=step, delay=delay, pause=pause):
                engine, prior = self.orange_field(selected=selected)
                before = read_history(self.store)[-1]
                stolen = []
                # Keep going past admission so a new track cannot relink to the missing car.
                for i in range(1, 75):
                    moving = max(0, i - pause) if step else 0
                    tip = self.orange(328 + step * moving, 277 + moving, small=True)
                    missed = i <= delay or (not pause and step and 3 <= i < 8)
                    samples = [] if missed else [tip]
                    board = engine.step((310 + i) / 60, samples)
                    row, = [r for r in board if r['id'] == prior['id']]
                    if row['position']['observed'] or row['current'] is not None:
                        stolen.append(i)
                engine.close('stopped')
                after, = [r for r in read_history(self.store) if r['id'] == before['id']]
                self.assertEqual(after['laps'], before['laps'])
                self.assertEqual(row['count'], 1)
                self.assertEqual(stolen, [])

    def test_shrinking_or_returning_car_stays_on_its_original_clock(self):
        for mode in ('alone', 'shrink', 'return', 'both'):
            with self.subTest(mode=mode):
                engine, prior = self.orange_field(together=mode != 'alone')
                for i in range(1, 7):
                    tip = self.orange(328 + 8 * i, 277 + i, small=True)
                    body = tip if mode == 'alone' else self.orange(304 + 8 * i, 268, small=mode == 'shrink')
                    samples = [] if mode == 'return' and i < 4 else [body]
                    if mode == 'both':
                        samples.insert(0, tip)
                    row, = engine.step((310 + i) / 60, samples)
                    self.assertEqual(row['id'], prior['id'])
                    self.assertEqual(row['position']['observed'], bool(samples))
                    if samples:
                        self.assertEqual(row['position']['bbox'], body.box)
                engine.close('stopped')
                laps = read_history(self.store)[-1]['laps']
                self.assertEqual(len(laps), 2)
                if mode != 'alone':
                    self.assertAlmostEqual(laps[-1]['duration'], 2., delta=.02)

    @staticmethod
    def painted_car(x, red):
        palette = (red,) + (0.,) * 8 + (1. - red, 0.)
        tone = {.5: (.235, -.05), .68: (.23, -.12)}.get(red, (.24, .02))
        return Observation((x, 30, 18, 10), palette, tone)

    def staggered_field(self):
        engine = Practice(self.store, [(380, 0), (380, 100)])
        for i in range(50):
            engine.step(i / 10, [self.painted_car(i * 10, .4), self.painted_car(100 + i * 10, .6)])
        return engine

    def test_staggered_returns_wait_for_persistent_evidence_before_learning(self):
        engine = self.staggered_field()
        box = self.painted_car
        before = {s.vehicle: s.id for s in engine.stints.values()}
        engine.step(6, [])
        for i in range(26):
            boxes = [box(150 + 10 * i, .4)]
            if i >= 12:
                boxes.append(box(150 + 10 * (i - 12), .6))
            board = engine.step((62 + i) / 10, boxes)
            if i in (10, 11):
                self.assertFalse(board)
            if i == 12:
                self.assertEqual([r['id'] for r in board], [1])
        self.assertEqual({r['id']: r['position']['bbox'][0] for r in board}, {1: 400, 2: 280})
        engine.close('stop')
        rows = read_history(self.store)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row['id'], before[row['vehicle']])
            self.assertEqual([t['method'] for t in row['tracks']], ['new', 'resume'])
            self.assertFalse(row['laps'])

    def test_missing_rival_on_first_vote_delays_recovery_by_one_sample(self):
        engine = self.staggered_field()
        for i in range(60, 82):
            boxes = [] if i == 78 else [self.painted_car(150 + 10 * (i - 60), .4)]
            if i >= 68:
                boxes.append(self.painted_car(150 + 10 * (i - 68), .6))
            board = engine.step(i / 10, boxes)
            if 78 <= i < 81:
                self.assertFalse(any(r['id'] != 1 for r in board))
        self.assertEqual({r['id'] for r in board if r['position']['observed']}, {1, 2})
        engine.close('stopped')
        self.assertEqual([[t['method'] for t in row['tracks']] for row in read_history(self.store)],
                         [['new', 'resume'], ['new', 'resume']])

    def test_staggered_cars_keep_both_clocks_when_the_second_was_seen_before_timeout(self):
        car = self.painted_car
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                engine = Practice(self.store, [(320, 0), (320, 100)])
                # Last seen at 4.4 and 4.9. Both return at 6.6, after gaps of 2.2 and 1.7 s.
                for i in range(50):
                    pair = [car(10 * i, .32), car(100 + 10 * i, .68)]
                    engine.step(i / 10, pair if i < 45 else pair[1:])
                before = read_history(self.store)[-2:]
                first, second = [row['vehicle'] for row in before]
                engine.step(5.8, [])
                for i in range(14):
                    pair = [car(110 + 10 * i, .32), car(220 + 10 * i, .68)]
                    board = engine.step((66 + i) / 10, pair[::-1] if reverse else pair)
                    seen = {r['id']: r for r in board if r['position']['observed']}
                    if i < 10:
                        self.assertFalse(seen)
                    elif i < 13:
                        self.assertEqual(set(seen), {first})
                self.assertEqual(set(seen), {first, second})
                self.assertEqual(seen[second]['position']['bbox'], pair[1].box)
                self.assertAlmostEqual(seen[second]['current'], .39)
                engine.close('stopped')
                for old, row in zip(before, read_history(self.store)[-2:]):
                    self.assertEqual((row['id'], row['laps']), (old['id'], old['laps']))
                    self.assertEqual([track['method'] for track in row['tracks']], ['new', 'resume'])

    def nearby_return(self, red, confirm, *, first_frame=0, start=66, third=None):
        engine = Practice(self.store, [(320, 0), (320, 100)])
        car = self.painted_car
        for i in range(50):
            boxes = [car(10 * i, .32)] if i <= 30 else []
            if i >= first_frame:
                boxes.append(car(690 - 10 * abs(i - 39), .68))
            if third:
                boxes.append(third(i))
            engine.step(i / 10, boxes)
        first, missing, *rivals = read_history(self.store)[-3 if third else -2:]
        # The first car resumes. The second reappears only 10 px from its old position.
        for i in range(54, start + confirm + 1):
            boxes = [car(100 + 10 * (i - 54), .32)]
            if i >= start:
                boxes.append(car(580 + 10 * (i - start), red))
            if third and (other := third(i)) is not None:
                boxes.append(other)
            board = engine.step(i / 10, boxes)
            if third:
                rival, = [r for r in board if r['id'] == rivals[0]['vehicle']]
                self.assertEqual(rival['position']['observed'], other is not None)
                board.remove(rival)
            if start - 1 <= i < start + confirm:
                self.assertEqual([r['id'] for r in board if r['position']['observed']], [first['vehicle']])
        self.assertEqual(len(board), 2)
        returned, = [r for r in board if r['id'] != first['vehicle']]
        self.assertEqual(returned['position']['bbox'], boxes[1].box)
        engine.close('stopped')
        rows = read_history(PracticeStore(self.ws, self.key))
        original, = [r for r in rows if r['id'] == missing['id']]
        self.assertEqual(original['laps'], missing['laps'])
        return original, returned, rows[-1]

    @staticmethod
    def third_car(case, start):
        def sample(i):
            if case == 'lost rival' and i >= start + 11:
                return None
            red, tone = (.62, (.23, -.12)) if case == 'twin' else (.5, (.31, .08))
            palette = (red,) + (0.,) * 8 + (1. - red, 0.)
            return Observation((60 + 4 * i, 140, 18, 10), palette,
                               None if case == 'no gallery' else tone)
        return sample if case else None

    def test_nearby_car_waits_for_three_votes_before_resuming(self):
        for start, case in product((66, 70), (None, 'clear')):
            with self.subTest(start=start, third=case):
                original, returned, _ = self.nearby_return(.68, 12, start=start, third=self.third_car(case, start))
                self.assertEqual(returned['id'], original['vehicle'])
                self.assertFalse(returned['review'])
                self.assertEqual([t['method'] for t in original['tracks']], ['new', 'resume'])

    def test_nearby_dispute_reopens_as_a_separate_review(self):
        cases = [(0, 66, None), (22, 66, None), (0, 70, None)]
        cases.extend(product((0,), (66, 70), ('tie', 'twin', 'no gallery', 'lost rival')))
        for first_frame, start, case in cases:
            with self.subTest(first_frame=first_frame, start=start, third=case):
                red = .5 if case in (None, 'tie') else .68
                old, returned, saved = self.nearby_return(
                    red, 20, first_frame=first_frame, start=start, third=self.third_car(case, start))
                self.assertEqual(old['seen'], 4.9)
                self.assertNotEqual(returned['id'], old['vehicle'])
                self.assertTrue(returned['review'] and saved['review'])
                self.assertEqual(saved['vehicle'], returned['id'])
                self.assertNotIn(saved['vehicle'], [v for v, *_ in self.store.profiles()])

    def test_a_new_faint_car_cannot_block_a_distinct_car_rejoining_nearby(self):
        for tone in (None, (.1, .02)):
            with self.subTest(tone=tone):
                engine = Practice(self.store, [(350, 0), (350, 120)])
                for i in range(90):
                    cars = []
                    if i < 50 or i >= 66:
                        x = 100 + 10 * i if i < 50 else 580 + 10 * (i - 66)
                        cars.append(Observation((x, 30, 18, 10), (.85,) + (0.,) * 8 + (.15, 0.), (.24, .02)))
                    if i >= 51:
                        # This new arrival has never resumed an earlier stint.
                        cars.append(Observation((100 + 10 * (i - 51), 90, 18, 10),
                                                (.16,) + (0.,) * 8 + (.84, 0.), tone))
                    board = engine.step(i / 10, cars)
                    if i == 49:
                        original, = board
                    if i >= 66:
                        seen = {r['id']: r['position']['bbox'] for r in board if r['position']['observed']}
                        self.assertEqual(seen.get(original['id']), cars[0].box)
                engine.close('stopped')
                saved, = [r for r in read_history(self.store) if r['vehicle'] == original['id']]
                self.assertEqual(saved['seen'], 8.9)
                self.assertFalse(saved['review'])

    def test_unresolved_exit_keeps_its_clock_without_blocking_a_new_arrival(self):
        engine = Practice(self.store, [(380, 0), (380, 100)])
        for i in range(41):
            engine.step(i / 10, [Observation((8 * i, 30, 18, 10))])
        for i in range(12):
            engine.step(7 + i / 10, [Observation((210 + 10 * i, 30, 18, 10))])
        self.assertEqual(engine.identifying, 1)
        key, = engine.candidates
        clock = engine.candidates[key]
        for at, y in ((9.4, 400), (9.5, 600)):
            engine.step(at, [Observation((50 * j, y, 18, 10)) for j in range(MAX_CARS - 1)])
        field = engine.attendance
        self.assertEqual(len(field.tracks), 2 * MAX_CARS)
        arrival = Observation((1000, 40, 18, 10))
        self.assertFalse(engine.step(9.6, [arrival]))
        self.assertIs(field.tracks[field.serial].observation, arrival)
        self.assertIs(engine.candidates[key], clock)
        self.assertEqual(field.tracks[key].seen, 8.1)
        engine.close('stopped')
        self.assertEqual(len(read_history(self.store)), 1)

    def test_stop_during_a_solo_return_saves_confirmed_motion_for_review(self):
        sample = LongLiveryTests.sample
        engine = Practice(self.store, [(380, 0), (380, 100)])
        for i in range(77):
            cars = [sample(100 + 10 * i, .55, .5)]
            if i <= 50:
                cars.append(sample(10 * i, .8, .7))
            elif i >= 65:
                cars.append(sample(200 + 10 * (i - 65), .8, .7))
            board = engine.step(i / 10, cars)
        self.assertEqual(len(board), 1)
        self.assertEqual(engine.identifying, 1)
        engine.close('stopped')
        self.assertEqual(engine.identifying, 0)
        rows = read_history(PracticeStore(self.ws, self.key))
        self.assertEqual(len(rows), 3)
        pending, = [row for row in rows if row['review']]
        self.assertEqual((pending['started'], pending['seen'], pending['laps']), (6.5, 7.6, []))
        self.assertNotIn(pending['vehicle'], {row['vehicle'] for row in rows if not row['review']})

    def test_one_pale_recovery_keeps_the_other_disputed_car_in_review(self):
        sample = LongLiveryTests.sample
        for x, lose_marks, delay in product((360, 620), (False, True), (0, 3)):
            with self.subTest(x=x, lose_marks=lose_marks, delay=delay):
                engine = Practice(self.store, [(380, 0), (380, 100)])
                for i in range(41):
                    board = engine.step(i / 10, [sample(5 * i, .8, .7), sample(160 + 5 * i, .55, .5)])
                first, second = [row['id'] for row in board]
                # Once the clear car resumes at 6.7, the remaining car still needs its own evidence.
                disputed = set()
                for i in range(22 + delay):
                    light = None if lose_marks and i >= 13 else .61
                    cars = [sample(200 + 5 * i, .76, .67), sample(x + 5 * i, .70, light)]
                    board = engine.step((55 + i) / 10, cars[:1] if i < delay else cars)
                    visible = {row['position']['bbox']: row for row in board if row['position']['observed']}
                    if i == 12:
                        resumed = visible.get(cars[0].box)
                    if cars[1].box in visible:
                        row = visible[cars[1].box]
                        disputed.add((row['id'], row['review']))
                engine.close('stopped')
                self.assertEqual(resumed and resumed['id'], first)
                self.assertIn(cars[1].box, visible)
                saved = read_history(self.store)[-1]
                self.assertEqual(disputed, {(saved['vehicle'], True)})
                self.assertNotIn(saved['vehicle'], (first, second))
                self.assertTrue(saved['review'])

    def disputed_short_return(self):
        engine = Practice(self.store, [(380, 0), (380, 100)])

        def box(x):
            return Observation((x, 30, 18, 10), (.5,) + (0.,) * 8 + (.5, 0.), (.24, .02))

        for i in range(50):
            engine.step(i / 10, [box(i * 10), box(100 + i * 10)])
        return engine, box

    def test_stop_during_disputed_return_includes_the_last_unsampled_position(self):
        engine, box = self.disputed_short_return()
        for i in range(17):
            engine.step((62 + i) / 10, [box(150 + i * 10)])
        self.assertFalse(engine.step(7.83, [box(313)]))
        self.assertEqual(engine.identifying, 1)
        engine.close('stopped')
        rows = read_history(PracticeStore(self.ws, self.key))
        self.assertEqual(len(rows), 3)
        pending, = [row for row in rows if row['review']]
        self.assertEqual((pending['started'], pending['seen'], pending['laps']), (6.2, 7.83, []))

    def test_disputed_short_return_expires_into_review_without_learned_views(self):
        engine, box = self.disputed_short_return()
        for i in range(35):
            board = engine.step((62 + i) / 10, [box(150 + i * 10)])
            if i == 19:
                self.assertFalse(board)
            if i == 20:
                self.assertTrue(board[0]['review'])
        self.assertEqual([row['id'] for row in board], [3])
        disputed, = [s for s in engine.stints.values() if s.review]
        self.assertFalse(disputed.memory.samples(20, 0))
        engine.close('stop')
        rows = read_history(self.store)
        self.assertEqual(len(rows), 3)
        self.assertTrue(next(row for row in rows if row['vehicle'] == 3)['review'])

    def test_return_within_absence_preserves_stint_and_completed_laps(self):
        import math
        engine = Practice(self.store, [(640, 0), (640, 300)])
        def car(t):
            return Observation((630 + 180 * math.sin(t * math.pi), 350 - 180 * math.cos(t * math.pi), 20, 20),
                               (0., 0., 1.))
        for i in range(161):
            board = engine.step(i / 30, [car(i / 30)])
        previous, = read_history(self.store)
        self.assertGreater(board[0]['count'], 0)
        for i in range(161, 281):
            board = engine.step(i / 30, [])
            if i > 220:
                self.assertFalse(board)
        for i in range(281, 315):
            board = engine.step(i / 30, [car(i / 30)])
        current, = read_history(self.store)
        self.assertEqual(current['id'], previous['id'])
        self.assertEqual(current['entry_id'], previous['entry_id'])
        self.assertEqual(current['vehicle_id'], previous['vehicle_id'])
        self.assertEqual([track['method'] for track in current['tracks']], ['new', 'resume'])
        self.assertEqual(current['laps'], previous['laps'])
        self.assertEqual(board[0]['id'], previous['vehicle'])
        self.assertEqual(board[0]['count'], len(previous['laps']))
        self.assertEqual(len(engine.stints), 1)
        self.assertEqual(len(engine.attendance.tracks), 1)
        engine.close('stopped')

    def test_arrival_before_timeout_can_finish_confirmation_after_timeout(self):
        engine = Practice(self.store, [(0, 0), (0, 100)])
        def box(x):
            return Observation((x, 20, 15, 10), (1., 0.))
        for i in range(13):
            engine.step(i / 10, [box(20 + 4 * i)])
        engine.step(19, [])
        for i in range(13):
            board = engine.step(20.9 + i / 10, [box(70 + 4 * i)])
        self.assertEqual(board[0]['id'], 1)
        self.assertEqual(len(read_history(self.store)), 1)
        engine.step(45, [])
        for i in range(13):
            board = engine.step(46 + i / 10, [box(118 + 4 * i)])
        self.assertEqual(board[0]['id'], 2)
        self.assertEqual({row['run'] for row in read_history(self.store)}, {self.store.run.id})

    def test_reassociation_requires_unique_evidence_on_both_sides(self):
        def track(key, at, x=100, palette=(1., 0.)):
            obs = Observation((x, 20, 22, 15), palette)
            return Track(key, at, at, obs, obs.center)
        old = {1: track(1, 1)}
        incoming = {3: track(3, 5, 120)}
        self.assertEqual(resolve_returns(old, incoming), ({3: 1}, set()))
        self.assertEqual(resolve_returns({**old, 2: track(2, 1, 128)}, incoming), ({}, {3}))
        self.assertEqual(resolve_returns(old, {**incoming, 4: track(4, 5, 90)}), ({}, {3, 4}))
        for rival in [track(3, 5, 400), track(3, 5, 120, (0., 1.)), track(3, 1), track(3, 21)]:
            self.assertEqual(resolve_returns(old, {3: rival})[0], {})
        old[1].uncertain = True
        self.assertEqual(resolve_returns(old, incoming), ({}, {3}))

    def test_reopening_keeps_original_identity_tracks_and_measurements(self):
        run, stint, car = timed_run.admit(self.store, None, 0)
        self.store.sample(stint, 3, (12, 13, 20, 20))
        timed_run.finish(self.store, run, 'stopped', lap=(stint, 1, 3, 2), leaving=[stint])
        original, = read_history(self.store)
        self.assertEqual(original['tracks'][0]['method'], 'new')
        PracticeStore.recover_library(self.ws)
        self.store.prepare()
        self.assertEqual(read_history(self.store), [original])
        _, _, number = timed_run.admit(self.store, None, 0, car)
        self.assertEqual(number, car)
        previous, later = read_history(self.store)
        self.assertEqual(later['entry_id'], original['entry_id'])
        self.assertEqual(later['vehicle_id'], original['vehicle_id'])
        assign_stint(VehicleLibrary(self.ws, self.key), stint, 'new')
        revised = read_history(self.store)[0]
        self.assertNotEqual(revised['entry_id'], original['entry_id'])
        self.assertNotEqual(revised['vehicle_id'], original['vehicle_id'])
        self.assertEqual(revised['tracks'], original['tracks'])
        self.assertEqual(revised['laps'], original['laps'])
        self.assertEqual(revised['revision'], 1)
        with self.ws.catalogue.transaction() as db:
            self.assertEqual(db.execute('SELECT vehicle FROM assignments WHERE car=? AND revision=0', (stint,)).fetchone()[0],
                             original['vehicle_id'])
            self.assertEqual(tuple(db.execute('SELECT * FROM positions').fetchone()), (stint, 3, 12, 13, 20, 20))

    def test_entries_are_isolated_and_survive_trash_and_restore(self):
        stint, car = self.store.admit(1, review=True)
        with self.assertRaises(Conflict):
            self.store.admit(2, car)
        self.store.end_run('stopped')
        old, = read_history(self.store)
        self.assertTrue(old['review'])
        assign_stint(VehicleLibrary(self.ws, self.key), stint, old['vehicle_id'])
        saved, = read_history(self.store)
        self.assertFalse(saved['review'])
        session, version = self.ws.catalogue.get(self.key)
        trash, _ = self.ws.catalogue.move_to_trash(session, version, 0)
        self.assertFalse(read_history(self.store))
        self.ws.catalogue.restore(trash)
        self.assertEqual([saved], read_history(self.store))
        key = 'b' * 24
        self.ws.catalogue.save(ActivitySession(key, 'Friday', date.today()))
        other = PracticeStore(self.ws, key)
        other.prepare()
        _, _, local = timed_run.admit(other, None, 1)
        self.assertEqual(local, car)
        self.assertNotEqual(read_history(other)[0]['vehicle_id'], saved['vehicle_id'])
        with self.assertRaises(Conflict):
            other.resume(stint, 2)
        with self.assertRaises(NotFound):
            assign_stint(VehicleLibrary(self.ws, key), stint, 'new')

    def test_stream_backpressure_and_lap_barrier(self):
        run, stint, _ = timed_run.admit(self.store, None, 1)
        self.store.start_stream()
        self.addCleanup(self.store.stop_stream)
        entered, unblock = threading.Event(), threading.Event()
        apply = Measurements.apply
        connections = []

        def slow_write(batch, db):
            connections.append((id(db), threading.get_ident()))
            entered.set()
            if not unblock.wait(5):
                raise TimeoutError()
            apply(batch, db)

        with patch.object(Measurements, 'apply', slow_write), ThreadPoolExecutor(1) as producer:
            self.store.sample(stint, 2, (1, 1, 10, 10))
            self.store.checkpoint(2)
            self.assertTrue(entered.wait(2))
            self.store.sample(stint, 3, (2, 1, 10, 10))
            self.store.checkpoint(3)
            self.assertEqual(read_history(self.store)[0]['seen'], 1)
            self.store.sample(stint, 4, (3, 1, 10, 10))
            blocked = producer.submit(self.store.checkpoint, 4)
            try:
                with self.assertRaises(TimeoutError):
                    blocked.result(timeout=.05)
            finally:
                unblock.set()
            blocked.result(timeout=3)
            self.store.flush(lap=(stint, 1, 4, 3))
            saved, = read_history(self.store)
            self.assertEqual(saved['seen'], 4)
            self.assertEqual(len(saved['laps']), 1)
            timed_run.finish(self.store, run, 'stopped', leaving=[stint])
            self.store.stop_stream()
        self.assertEqual(len(connections), 5)
        self.assertEqual(len(set(connections)), 1)
        self.assertNotEqual(connections[0][1], threading.get_ident())
        with self.ws.catalogue.transaction() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM positions').fetchone()[0], 3)

    def test_writer_rolls_back_and_rejects_later_laps_on_failure(self):
        run, stint, _ = timed_run.admit(self.store, None, 0)
        self.store.start_stream()
        self.store.sample(stint, 1, (0, 1, 20, 20))
        self.store.flush(lap=(stint, 1, 1, 1))
        self.store.sample(stint, 2, (2, 1, 20, 20))
        self.store.sample(stint, 1, (3, 1, 20, 20))
        self.store.flush(wait=False)
        with self.assertRaises(CatalogueUnavailable):
            self.store.flush(lap=(stint, 2, 2, 1))
        with self.assertRaises(CatalogueUnavailable):
            self.store.stop_stream()
        self.assertIsNone(self.store.writer)
        PracticeStore.recover_library(self.ws)
        row, = read_history(self.store)
        self.assertEqual((row['reason'], row['seen'], len(row['laps'])), ('interrupted', 1, 1))
        with self.ws.catalogue.transaction() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM positions').fetchone()[0], 1)
            self.assertEqual(db.execute('PRAGMA integrity_check').fetchone()[0], 'ok')

    def test_route_recovery_requires_motion_direction_appearance_and_no_rival(self):
        def path(key, start, steps, palette):
            def sample(x):
                return Observation((x, 30, 18, 10), palette)
            first = sample(steps[0])
            track = Track(key, start, start, first, first.center)
            for i, x in enumerate(steps[1:], 1):
                track.update(start + i / 10, sample(x))
            return track

        white = (0., 0., 1.)
        old = path(1, 0, list(range(0, 700, 10)), white)
        earlier_lane = list(range(100, 250, 10))
        incoming = path(2, 10, earlier_lane, white)
        self.assertEqual(resolve_returns({1: old}, {2: incoming})[0], {2: 1})
        rival = path(3, 10, earlier_lane, white)
        self.assertFalse(resolve_returns({1: old}, {2: incoming, 3: rival})[0])
        for other in (path(2, 10, earlier_lane[::-1], white), path(2, 10, earlier_lane, (0., 1., 0.))):
            self.assertFalse(resolve_returns({1: old}, {2: other})[0])
        green = (0., 0., .5, 0., 0., 0., 0., 0., .5)
        red = (.5, 0., 0., 0., 0., 0., 0., 0., .5)
        missing = path(1, 0, list(range(0, 700, 10)), green)
        arrival = path(2, 10, earlier_lane, green)
        other = path(3, 10, earlier_lane, red)
        self.assertEqual(resolve_returns({1: missing, 3: other}, {2: arrival}), ({2: 1}, set()))
        similar = path(3, 10, earlier_lane, green)
        self.assertEqual(resolve_returns({1: missing, 3: similar}, {2: arrival}), ({}, {2}))
        self.assertEqual(resolve_returns({1: missing}, {2: arrival, 3: similar}), ({}, {2, 3}))

        for i in range(500):
            incoming.update(12 + i / 10, incoming.observation)
        self.assertLessEqual(len(incoming.trail), 360)


class StationaryPassTests(unittest.TestCase):
    @staticmethod
    def box(x, y, w, h, area, white=.6):
        return Observation((x, y, w, h), (0.,) * 9 + (white, 1 - white),
                           (.04, .03), (.42, .55), area)

    def approach(self):
        field = Attendance()
        # White stops after a second. The newcomer has only six detections.
        for frame in range(81):
            boxes = [self.box(47 + 2 * min(frame, 60), 71, 14, 22, 129., .75)]
            if frame >= 75:
                step = frame - 75
                boxes.append(self.box(103 + 8 * step, 17 + 6 * step, 21, 17, 129., .41))
            field.update(frame / 60, boxes)
        stopped, passing = field.tracks.values()
        self.assertTrue(stopped.confirmed)
        self.assertEqual((passing.hits, len(passing.trail)), (6, 2))
        return field, stopped, passing

    def overlap(self):
        field, stopped, passing = self.approach()
        last = stopped.observation
        evidence = passing.hits, passing.signature, list(passing.trail)
        overlap = [(150, 53, 31, 40, 259.), (159, 61, 22, 32, 245.),
                   (167, 67, 21, 26, 255.), (168, 72, 29, 22, 254.5)]
        for frame, box in enumerate(overlap, 81):
            merged = self.box(*box)
            field.update(frame / 60, [merged])
            self.assertIs(stopped.observation, last)
            self.assertEqual(stopped.seen, 80 / 60)
            self.assertIs(passing.observation, merged)
            self.assertFalse(passing.confirmed)
            self.assertEqual((passing.hits, passing.signature, list(passing.trail)), evidence)
        return field, stopped, passing

    def test_a_short_approach_can_pass_a_stopped_car_without_taking_its_identity(self):
        field, stopped, passing = self.overlap()
        white = self.box(168, 72, 13, 22, 121.5, .77)
        moving = self.box(185, 79, 20, 18, 108.5)
        field.update(85 / 60, [moving, white])
        self.assertIs(stopped.observation, white)
        self.assertIs(passing.observation, moving)
        self.assertEqual(passing.hits, 7)

    def test_the_moving_car_can_emerge_before_the_stopped_car(self):
        field, stopped, passing = self.overlap()
        field.update(85 / 60, [self.box(185, 79, 20, 18, 108.5)])
        self.assertEqual(stopped.seen, 80 / 60)
        self.assertEqual(passing.hits, 6)
        white = self.box(168, 72, 13, 22, 121.5, .77)
        moving = self.box(192, 85, 20, 20, 109.5)
        field.update(86 / 60, [white, moving])
        self.assertIs(stopped.observation, white)
        self.assertIs(passing.observation, moving)

    def test_the_stopped_car_can_reappear_alone(self):
        field, stopped, passing = self.overlap()
        white = self.box(168, 72, 13, 22, 121.5, .77)
        field.update(85 / 60, [white])
        self.assertIs(stopped.observation, white)
        self.assertIsNot(passing.observation, white)

    def test_weak_or_separate_detections_do_not_start_a_shared_pass(self):
        for case in ('no area', 'single area', 'two boxes'):
            with self.subTest(case=case):
                field, stopped, passing = self.approach()
                area = {'no area': None, 'single area': 128., 'two boxes': 259.}[case]
                box = self.box(150, 64, 31, 29, area)
                boxes = [box]
                if case == 'two boxes':
                    boxes.append(self.box(151, 45, 21, 17, 129., .41))
                field.update(81 / 60, boxes)
                self.assertIs(stopped.observation, box)
                self.assertIsNone(passing.shared_with)
                if case == 'two boxes':
                    self.assertIs(passing.observation, boxes[1])


class HiddenBendTests(unittest.TestCase):
    @staticmethod
    def lights(x, y, level=.92):
        return Observation((x, y, 10, 16), (0.,) * 9 + (.74, .26), (.03, .02), (.68, level))

    @classmethod
    def field(cls, count=1, prior_light=.86, *, views=None):
        field = Attendance()
        views = views or {}
        for key in range(1, count + 1):
            # Two visits to the same exit. Only the first has a known return.
            edge = Observation((0, 500, 9, 12), (0.,) * 7 + (.35, 0., .25, .40),
                               (.20, .09), (.45, .39))
            shell = Observation((250, 350, 29, 18), (0.,) * 9 + (.35, .65), (.05, .02), (.4, .5))
            car = Track(key, 600 / 60, 1156 / 60, edge, shell.center, (-320., -124.),
                        hits=400, confirmed=True, signature=shell.palette)
            car.trail.clear()
            car.trail.extend((f / 60, shell) for f in range(600, 745, 5))
            car.trail.extend([(745 / 60, edge), (826 / 60, cls.lights(6, 338)),
                              (831 / 60, cls.lights(27, 345, prior_light))])
            car.trail.extend((f / 60, view) for f in range(836, 1155, 5)
                             if (view := views.get(f, shell)) is not None)
            car.trail.append((1155 / 60, edge))
            field.tracks[key] = car
        field.serial = count
        return field

    def test_early_tail_does_not_claim_the_hidden_car(self):
        tail = Observation((0, 332, 4, 12), (0.,) * 9 + (.53, .47), (.08, .04), (.52, .69))
        field = self.field()
        field.update(1209 / 60, [tail])
        self.assertEqual(field.tracks[1].seen, 1156 / 60)

    def test_second_moving_light_recovers_the_original_track(self):
        field = self.field()
        car = field.tracks[1]
        field.update(1232 / 60, [self.lights(12, 300)])
        self.assertEqual(car.seen, 1156 / 60)
        second = self.lights(11, 306)
        field.update(1233 / 60, [second])
        self.assertIs(car.observation, second)
        self.assertEqual(car.seen, 1233 / 60)

    def test_late_return_requires_a_unique_moving_pair_on_the_timed_route(self):
        for case in ('return', 'not timed', 'reverse', 'expired', 'two owners', 'two boxes',
                     'broken history', 'different templates'):
            with self.subTest(case=case):
                views = {881: self.lights(300, 240), 886: self.lights(250, 240)}
                if case == 'broken history':
                    views[881] = None
                    views[876] = self.lights(300, 240)
                if case == 'different templates':
                    views[881] = self.lights(270, 240, .54)
                field = self.field(2 if case == 'two owners' else 1, views=views)
                options = {} if case == 'not timed' else dict(timed=set(field.tracks))
                start = 1285 if case == 'expired' else 1283
                for frame, x in enumerate((250, 256 if case == 'reverse' else 244), start):
                    level = .54 if case == 'different templates' and frame == start else .92
                    boxes = [self.lights(x, 240, level)]
                    if case == 'two boxes':
                        boxes.append(self.lights(x, 266))
                    field.update(frame / 60, boxes, **options)
                    expected = frame if case == 'return' and frame > start else 1156
                    self.assertEqual(field.tracks[1].seen, expected / 60)

    def test_a_capture_pause_expires_the_first_view(self):
        field = self.field()
        field.update(1232 / 60, [self.lights(12, 300)])
        field.update(1244 / 60, [self.lights(11, 306)])
        self.assertEqual(field.tracks[1].seen, 1156 / 60)
        field.update(1245 / 60, [self.lights(14, 309)])
        self.assertEqual(field.tracks[1].seen, 1245 / 60)

    def test_missing_lights_require_the_right_body_at_the_right_time(self):
        for start, darkness, accepted in [(1261, .65, True), (1209, .65, False), (1261, .25, False)]:
            with self.subTest(start=start, darkness=darkness):
                field = self.field()
                for frame in (start, start + 1):
                    shell = Observation((246 + (frame - start) * 12, 340, 27, 22),
                                        (0.,) * 9 + (1 - darkness, darkness), (.04, .02), (.4, .5))
                    field.update(frame / 60, [shell])
                self.assertEqual(field.tracks[1].seen, (start + 1 if accepted else 1156) / 60)

    def test_a_return_cannot_displace_an_active_car(self):
        field = self.field()
        first = self.lights(12, 300)
        field.update(1232 / 60, [first])
        field.serial = 2
        field.tracks[2] = Track(2, 1100 / 60, 1232 / 60, first, first.center, confirmed=True)
        second = self.lights(11, 306)
        field.update(1233 / 60, [second])
        self.assertIs(field.tracks[2].observation, second)
        self.assertEqual(field.tracks[1].seen, 1156 / 60)

    def test_smaller_return_requires_a_separate_coloured_neighbour_and_matching_contour(self):
        for case in ('split', 'alone', 'overlap', 'same colour', 'distant', 'no area',
                     'small area', 'narrow', 'two owners', 'confirmed rival'):
            with self.subTest(case=case):
                field = self.field(2 if case == 'two owners' else 1)
                palette = (0.,) * 9 + (.5, .5)
                old = Observation((315, 284, 32, 24), palette, (.03, .02), (.39, .55), 211.5)
                for car in field.tracks.values():
                    index = next(i for i, (t, _) in enumerate(car.trail) if t == 866 / 60)
                    car.trail[index] = (866 / 60, old)
                area = {'no area': None, 'small area': 75.}.get(case, 112.)
                width = 14 if case == 'narrow' else 18
                colour = (.05, .04) if case == 'same colour' else (.34, .11)
                top = {'overlap': 248, 'distant': 210}.get(case, 240)
                for frame, x in enumerate((294, 291), 1272):
                    shell = Observation((x, 254, width, 20), palette, (.05, .04), (.40, .48), area)
                    rival = Observation((x + 8, top, 10, 10), palette, colour, (.42, .49), 54.)
                    field.update(frame / 60, [shell] if case == 'alone' else [shell, rival])
                    if case == 'confirmed rival' and frame == 1272:
                        self.assertIs(field.tracks[2].observation, rival)
                        field.tracks[2].confirmed = True
                    expected = frame if frame == 1273 and case == 'split' else 1156
                    self.assertEqual(field.tracks[1].seen, expected / 60)
                if case == 'split':
                    self.assertIs(field.tracks[1].observation, shell)
                if case in ('split', 'confirmed rival'):
                    self.assertIs(field.tracks[2].observation, rival)

    def test_ambiguous_or_stationary_lights_do_not_recover_a_car(self):
        for case in ('two cars', 'two boxes', 'stationary', 'one bright sample', 'interrupted'):
            with self.subTest(case=case):
                count = 2 if case == 'two cars' else 1
                field = self.field(count, .55 if case == 'one bright sample' else .86)
                first = self.lights(12, 300)
                second = first if case == 'stationary' else self.lights(11, 306)
                frames = [[first], [second]]
                if case == 'two boxes':
                    frames[0].append(self.lights(19, 307))
                    frames[1].append(self.lights(20, 313))
                if case == 'interrupted':
                    frames.insert(1, [])
                for frame, boxes in enumerate(frames, 1232):
                    field.update(frame / 60, boxes)
                    for key in range(1, count + 1):
                        self.assertEqual(field.tracks[key].seen, 1156 / 60)


class FastSegmentTests(unittest.TestCase):
    green = (-.16, -.17)
    neutral = (.02, .01)
    white = (0.,) * 9 + (.6, .4)

    def box(self, x, color=None):
        return Observation((x - 25, 90, 50, 20), self.white, color or self.green)

    def car(self, key, x=900, color=None):
        old = self.box(x, color)
        car = Track(key, 0., 2., old, old.center, velocity=(-1600., 0.), hits=50, confirmed=True)
        for i in range(1, 4):
            car.trail.append((i * .08, self.box(x - 140 * i, color)))
        return car

    def replay(self, tracks, boxes, at=2.25):
        field = Attendance()
        field.tracks = {t.key: t for t in tracks}
        field.serial = max(field.tracks)
        return {t.key: t.observation.center for t in field.update(at, boxes) if t.seen == at}

    def test_fast_return_requires_direction_route_and_recent_colour(self):
        target = self.box(480)
        self.assertEqual(self.replay([self.car(1)], [target]), {1: target.center})
        reverse = self.car(1)
        reverse.velocity = (1600., 0.)
        missing = self.car(1)
        missing.trail.clear()
        for car in (reverse, missing):
            self.assertFalse(self.replay([car], [target]))
        self.assertFalse(self.replay([self.car(1)], [self.box(480, (.2, .1))]))
        self.assertFalse(self.replay([self.car(1)], [target], 2.4))

    def test_competition_and_fresh_tracks_veto_the_bridge(self):
        target = self.box(480)
        self.assertFalse(self.replay([self.car(1), self.car(2)], [target]))
        self.assertFalse(self.replay([self.car(1)], [target, self.box(490)]))
        fresh = self.car(2, 500)
        fresh.seen = 2.24
        self.assertEqual(self.replay([self.car(1), fresh], [target]), {2: target.center})

    def test_neutral_return_needs_two_other_traversals_and_preserves_order(self):
        def race(count, reverse=False, *, tone=self.neutral):
            cars = [self.car(1, 900, self.neutral), self.car(2, 1110, self.neutral)]
            for k in range(count):
                witness = self.car(3 + k, 900, self.neutral)
                witness.trail.extend((1 + t, self.box(o.center[0] + 210, self.neutral))
                                     for t, o in list(witness.trail))
                witness.seen = 1.3
                cars.append(witness)
            boxes = [self.box(480, tone), self.box(690, tone)]
            return self.replay(cars, boxes[::-1] if reverse else boxes)

        self.assertNotIn(2, race(1))
        for reverse in (True, False):
            self.assertEqual(race(2, reverse), {1: (480, 100), 2: (690, 100)})
        # The two-witness bridge includes the cutoff, unlike ordinary neutral matching.
        self.assertEqual(race(2, tone=(.075, 0.)), {1: (480, 100), 2: (690, 100)})
        self.assertNotIn(2, race(2, tone=(.076, 0.)))

    def test_fast_jump_cannot_create_a_passage(self):
        gate = Clock([(600, 0), (600, 200)], LIVE)
        gate.observe(2., (900, 100))
        gate.start = Crossing(0.)
        self.assertIsNone(gate.observe(2.25, (480, 100)))
        self.assertIsNone(gate.start)



class DetectionOrderTests(unittest.TestCase):
    def test_discovery_breaks_area_ties_before_the_car_limit(self):
        blank = np.zeros((720, 1280, 3), np.uint8)
        image = blank.copy()
        for i in range(MAX_CARS + 1):
            x = 20 + 60 * i
            image[80:90, x:x + 20] = 255
        find = cv2.findContours

        def reversed_contours(*args):
            contours, hierarchy = find(*args)
            return contours[::-1], hierarchy

        def scan():
            detector = Discovery([])
            for _ in range(9):
                detector.detect(blank)
            return detector.detect(image)

        normal = scan()
        with patch.object(cv2, 'findContours', reversed_contours):
            reversed_scan = scan()
        self.assertEqual(len(normal), MAX_CARS)
        self.assertEqual(normal, reversed_scan)
        self.assertEqual({o.contour_area for o in normal}, {19 * 9})

    def test_new_numbers_and_fragment_suppression_ignore_input_order(self):
        first = Observation((220, 40, 32, 20))
        second = Observation((20, 40, 22, 12))
        fragment = Observation((40, 42, 8, 7))
        for order in permutations((first, second, fragment)):
            with self.subTest(order=order):
                field = Attendance()
                inputs = list(order)
                field.update(0., inputs)
                self.assertEqual(tuple(inputs), order)
                self.assertEqual({k: car.observation for k, car in field.tracks.items()},
                                 {1: first, 2: second})

    def test_equal_cost_matches_do_not_depend_on_the_candidate_index(self):
        old = Observation((50, 60, 20, 10))
        pairs = [
            (Observation((48, 60, 20, 10)), Observation((52, 60, 20, 10))),
            (old, Observation(old.box, chroma=(.3, .1))),
            (Observation(old.box, markings=(.4, .3)), Observation(old.box, markings=(.4, .5))),
        ]
        for pair in pairs:
            with self.subTest(pair=pair):
                winners = []
                for order in (pair, pair[::-1]):
                    field = Attendance()
                    car = Track(1, 0., 2., old, old.center, hits=40, confirmed=True)
                    field.tracks[1] = car
                    field.serial = 1
                    field.update(2.02, list(order))
                    self.assertEqual(car.seen, 2.02)
                    self.assertIn(car.observation, pair)
                    winners.append(car.observation)
                self.assertEqual(*winners)

    def test_contour_coverage_beats_a_larger_bounding_box(self):
        dense = Observation((50, 30, 20, 12), contour_area=200)
        sparse = Observation((55, 32, 24, 16), contour_area=80)
        for order in ([dense, sparse], [sparse, dense]):
            field = Attendance()
            field.update(0., order)
            car, = field.tracks.values()
            self.assertIs(car.observation, dense)

    def test_last_track_slot_goes_to_the_same_car_in_both_orders(self):
        # Recording B had one slot left at frame 797. Both boxes are isolated.
        car = Observation((823, 146, 19, 16))
        speck = Observation((64, 148, 11, 9))
        for order in ([car, speck], [speck, car]):
            field = Attendance()
            field.update(0., [Observation((50 * i, 620, 20, 10)) for i in range(MAX_CARS)])
            field.update(.1, [Observation((50 * i, 400, 20, 10)) for i in range(MAX_CARS - 1)])
            field.update(.2, order)
            self.assertEqual(len(field.tracks), MAX_CARS * 2)
            self.assertIs(field.tracks[field.serial].observation, car)


class ManualAttendanceTests(unittest.TestCase):
    def test_only_an_isolated_arrival_can_replace_an_expired_choice_in_a_full_field(self):
        arrival = Observation((300, 100, 20, 12))
        for case in ('expired', 'at deadline', 'provisional', 'fragment', 'automatic'):
            with self.subTest(case=case):
                field = Attendance(selected_only=case != 'automatic')
                field.serial = 2 * MAX_CARS
                for k in range(1, field.serial + 1):
                    box = Observation((k * 45, 400, 16, 12))
                    field.tracks[k] = Track(k, 0., 3.95, box, box.center, confirmed=True)
                field.tracks[1].seen = 2. if case == 'at deadline' else 1.
                if case == 'provisional':
                    field.tracks[2].confirmed = False
                    field.tracks[2].first = 3.9
                boxes = [arrival]
                if case == 'fragment':
                    boxes = [field.tracks[2].observation, Observation((93, 400, 10, 8))]
                field.update(4., boxes)
                self.assertEqual(len(field.tracks), 2 * MAX_CARS)
                self.assertEqual(1 in field.tracks, case != 'expired')
                if case == 'expired':
                    self.assertIs(field.tracks[field.serial].observation, arrival)
                    self.assertFalse(field.tracks[field.serial].confirmed)

    def test_joint_loss_only_offers_a_bright_return_for_a_new_click(self):
        for case in ('fresh choice', 'already timed', 'dim', 'automatic'):
            with self.subTest(case=case):
                field = Attendance(selected_only=case != 'automatic')
                for key, x in enumerate((0, 600), 1):
                    box = HiddenBendTests.lights(x, 500)
                    car = Track(key, 0., 3., box, box.center, hits=31, confirmed=True, signature=box.palette)
                    car.trail.extend((i / 10, box) for i in range(1, 31))
                    field.tracks[key] = car
                field.serial = 2
                light = HiddenBendTests.lights(6, 350, .6 if case == 'dim' else .92)
                field.update(4.35, [light], timed={1} if case == 'already timed' else set())
                self.assertEqual(field.tracks[1].seen, 4.35 if case == 'fresh choice' else 3.)
                self.assertEqual(field.tracks[2].seen, 3.)

    def test_only_a_stale_selected_clock_rejects_a_weak_match(self):
        # With a 160 px search radius, 120 px gives exactly 1.5 and 121 px exceeds it.
        for case in ('weak', 'at limit', 'recent', 'not selected', 'automatic'):
            with self.subTest(case=case):
                field = Attendance(selected_only=case != 'automatic')
                old = Observation((0, 500, 16, 12))
                car = Track(1, 0., 2., old, old.center, confirmed=True)
                field.tracks[1] = car
                field.serial = 1
                other = Observation((120 if case == 'at limit' else 121, 500, 16, 12))
                field.update(3. if case == 'recent' else 3.5, [other],
                             timed=() if case == 'not selected' else {1})
                self.assertIs(car.observation, old if case == 'weak' else other)


class PendingCapacityTests(unittest.TestCase):
    arrival = Observation((820, 140, 19, 16))
    speck = Observation((640, 160, 9, 8))

    @staticmethod
    def expiring_field(*, seen=1., previous=20.875, full=False):
        field = Attendance()
        old = Observation((0, 510, 14, 13))
        field.tracks[1] = Track(1, 0., seen, old, old.center, confirmed=True)
        field.serial = 1
        field.update(previous - .05, [Observation((50 * i, 620, 20, 10)) for i in range(MAX_CARS)])
        count = MAX_CARS - 1 if full else MAX_CARS - 2
        field.update(previous, [Observation((50 * i, 400, 20, 10)) for i in range(count)])
        return field

    def test_two_arrivals_share_one_reserve_until_the_next_expiry(self):
        third = Observation((100, 140, 5, 5))
        for order in permutations([third, self.arrival, self.speck]):
            field = self.expiring_field()
            old = field.tracks[1]
            # At 16 Hz the next frame is exactly the old car's 20-second deadline.
            field.update(20.9375, list(order), pending=frozenset({2}))
            self.assertEqual(len(field.tracks), 2 * MAX_CARS + 1)
            self.assertIs(field.tracks[1], old)
            self.assertIs(field.tracks[field.serial - 1].observation, self.arrival)
            self.assertIs(field.tracks[field.serial].observation, self.speck)
            field.update(21., [], pending=frozenset({2}))
            self.assertNotIn(1, field.tracks)
            self.assertEqual(len(field.tracks), 2 * MAX_CARS)

    def test_matching_an_existing_track_does_not_count_as_a_first_arrival(self):
        field = self.expiring_field(full=True)
        matched = field.tracks[2]
        field.update(20.9375, [matched.observation, self.arrival], pending=frozenset({2}))
        self.assertEqual(matched.seen, 20.9375)
        self.assertEqual(len(field.tracks), 2 * MAX_CARS)

    def test_pending_clock_expiring_in_this_frame_cannot_enable_an_extra_slot(self):
        field = self.expiring_field()
        field.serial += 1
        key = field.serial
        field.tracks[key] = Track(key, 20., 20.5, self.speck, self.speck.center)
        field.update(20.9375, [self.arrival, self.speck], pending=frozenset({key}))
        self.assertNotIn(key, field.tracks)
        self.assertEqual(len(field.tracks), 2 * MAX_CARS)

    def test_no_advance_slot_without_pending_or_a_reliable_imminent_expiry(self):
        for options, pending in (({}, set()), (dict(seen=1.01), {2}), (dict(previous=20.8), {2})):
            with self.subTest(options=options, pending=pending):
                field = self.expiring_field(**options)
                field.update(20.9375, [self.speck, self.arrival], pending=frozenset(pending))
                self.assertEqual(len(field.tracks), 2 * MAX_CARS)
                self.assertIs(field.tracks[field.serial].observation, self.arrival)

    @staticmethod
    def field(*, gap=1.5, prior_seen=2., offset=2):
        field = Attendance()
        old = Observation((0, 510, 14, 13))
        last = Observation((offset, 510, 14, 13))
        field.tracks[1] = Track(1, 0., prior_seen, old, old.center, confirmed=True)
        field.tracks[2] = Track(2, 5., 8. - gap, last, last.center, confirmed=True)
        # Fill the other slots with recent, unrelated detections.
        field.serial = 2 * MAX_CARS
        for key in range(3, field.serial + 1):
            obs = Observation((45 * key, 650, 14, 12))
            field.tracks[key] = Track(key, 7.9, 7.9, obs, obs.center)
        return field

    def test_only_one_extra_arrival_without_consuming_pending_evidence(self):
        for order in permutations([self.speck, self.arrival]):
            field = self.field(gap=2.)
            old, waiting = field.tracks[1], field.tracks[2]
            other = Track(3, 5., 6.5, waiting.observation, waiting.origin, confirmed=True)
            field.tracks[3] = other
            pending = frozenset({2, 3})
            present = field.update(8., list(order), pending=pending)
            self.assertEqual(present, [old, waiting, other])
            self.assertEqual(len(field.tracks), 2 * MAX_CARS + 1)
            self.assertIs(field.tracks[field.serial].observation, self.arrival)
            self.assertFalse(field.tracks[field.serial].confirmed)
            field.update(8.05, [self.speck], pending=pending)
            self.assertEqual(len(field.tracks), 2 * MAX_CARS + 1)
            self.assertEqual((old.seen, waiting.seen, other.seen), (2., 6., 6.5))

    def test_pending_track_matched_this_frame_no_longer_frees_a_slot(self):
        field = self.field()
        waiting = field.tracks[2]
        field.update(8., [self.arrival, waiting.observation], pending=frozenset({2}))
        self.assertEqual(waiting.seen, 8.)
        self.assertEqual(len(field.tracks), 2 * MAX_CARS)

    def test_capacity_requires_a_distinct_older_owner_and_a_recent_matching_endpoint(self):
        for options, pending in ((dict(gap=1.), {2}), (dict(gap=2.01), {2}),
                                 (dict(prior_seen=3.), {2}), (dict(offset=200), {2}),
                                 ({}, {1, 2}), ({}, set())):
            with self.subTest(options=options, pending=pending):
                field = self.field(**options)
                field.update(8., [self.arrival], pending=frozenset(pending))
                self.assertEqual(len(field.tracks), 2 * MAX_CARS)

    def test_uncertain_evidence_on_either_side_cannot_extend_capacity(self):
        for key in (1, 2):
            with self.subTest(key=key):
                field = self.field()
                field.tracks[key].uncertain = True
                field.update(8., [self.arrival], pending=frozenset({2}))
                self.assertEqual(len(field.tracks), 2 * MAX_CARS)


class TrafficIdentityTests(unittest.TestCase):
    white = (0.,) * 9 + (1., 0.)

    def test_equal_claims_need_a_close_second_box_to_keep_both_identities(self):
        # Both cars predict x=60. Only the nearer alternative falls within the cost margin.
        for x, reverse in product((70, 71), (False, True)):
            with self.subTest(x=x, reverse=reverse):
                field = Attendance()
                for frame in range(12):
                    field.update(frame / 10, [Observation((p, 30, 10, 10), self.white)
                                              for p in (frame * 5, 120 - frame * 5)])
                boxes = [Observation((p, 30, 10, 10), self.white) for p in (60, x)]
                cars = field.update(1.2, boxes[::-1] if reverse else boxes)
                self.assertEqual([c.key for c in cars], [1, 2])
                self.assertEqual([c.uncertain for c in cars], [x == 71] * 2)
                self.assertEqual([c.observation.box[0] for c in cars], [60, 70] if x == 70 else [55, 65])

    def test_reviewed_clock_waits_for_a_pale_body_after_a_slow_loss(self):
        def palette(white):
            return (0.,) * 9 + (white, 1. - white)

        def resumes(*, white=.24, prior=.4, at=1.2, last=(0., 0.), history=(0., 0.),
                    manual=False, timed=True, reviewed=True, fragment=None, reverse=False):
            field = Attendance(selected_only=manual)
            body = Observation((10, 50, 24, 18), palette(prior), history)
            car = Track(1, 0., .88, body, body.center, (30., 0.), hits=8, confirmed=True, signature=body.palette)
            car.trail.extend((i / 10, body) for i in range(1, 7))
            old = car.observation = Observation(body.box, body.palette, last)
            field.tracks[1] = car
            field.serial = 1
            candidate = Observation((36, 50, 24, 18), palette(white), (0., 0.))
            self.assertLess(car.score(at, candidate), 1.5)
            visible = [candidate] if fragment is None else [fragment, candidate]
            field.update(at, visible[::-1] if reverse else visible,
                         timed={1} if timed else (), reviewed={1} if reviewed else ())
            if car.observation is not candidate:
                self.assertIs(car.observation, old)
                self.assertEqual(car.seen, .88)
            return car.observation is candidate

        with self.subTest(at=1.001):
            self.assertFalse(resumes(at=1.001))
        for options in (dict(at=1.), dict(white=.25), dict(prior=.25), dict(last=(.1, 0.)),
                        dict(history=(.1, 0.)), dict(manual=True), dict(timed=False), dict(reviewed=False)):
            with self.subTest(options=options):
                self.assertTrue(resumes(**options))
        # A small coloured patch within the split radius can explain a bright detection.
        for x, tint, accepted in ((66, .25, False), (66, .24, True), (80, .25, True)):
            fragment = Observation((x, 57, 4, 4), palette(0.), (tint, 0.))
            for reverse in (False, True):
                with self.subTest(x=x, tint=tint, reverse=reverse):
                    self.assertEqual(resumes(white=.7, fragment=fragment, reverse=reverse), accepted)

    def test_weak_return_near_a_fast_exit_needs_more_than_a_pale_history(self):
        def resumes(distance, *, speed=100 / .12, manual=False, white=.4):
            field = Attendance(selected_only=manual)
            palette = (0.,) * 9 + (white, 1. - white)
            body = Observation((100, 100, 16, 12), palette, (.03, .02))
            car = Track(1, 0., 1., body, body.center, (-speed, 0.), hits=8, confirmed=True, signature=palette)
            car.trail.extend((i / 10, body) for i in range(1, 7))
            field.tracks[1] = car
            field.serial = 1
            other = Observation((100, 100 + distance, 16, 12), palette, (.03, .02))
            self.assertGreater(car.score(1.6, other), 1.5)
            field.update(1.6, [other], timed={1}, reviewed={1})
            if car.observation is body:
                self.assertIs(field.tracks[2].observation, other)
            return car.observation is other

        # The prediction ends 100 px from the exit. Keep a return at the boundary.
        self.assertFalse(resumes(99))
        self.assertTrue(resumes(100))
        self.assertTrue(resumes(101))
        self.assertTrue(resumes(99, manual=True))
        self.assertTrue(resumes(99, white=.25))
        self.assertTrue(resumes(125, speed=0.))

    def test_a_weak_neutral_return_cannot_take_a_reviewed_clock_after_a_fast_white_exit(self):
        # A clipped last box can be dim even when the car has a mostly white history.
        reject = ('weak', 'dim exit', 'past horizon', 'zero tone')
        for case in (*reject, 'at horizon', 'at cost limit', 'at speed limit', 'untimed', 'trusted',
                     'dark', 'at white threshold', 'tinted', 'short history', 'coloured return', 'no tone'):
            with self.subTest(case=case):
                field = Attendance()
                white = {'dark': .2, 'at white threshold': .5}.get(case, .8)
                palette = (0.,) * 9 + (white, 1. - white)
                tone = (.24, .02) if case == 'tinted' else (.03, .02)
                body = Observation((40, 500, 18, 16), palette, tone)
                speed = 40 / .12 if case == 'at speed limit' else 500.
                car = Track(1, 0., .88, body, body.center, (-speed, 0.), hits=8, confirmed=True, signature=palette)
                samples = 6 if case == 'short history' else 7
                car.trail.extend((i / 10, body) for i in range(1, samples))
                center = .62 if case == 'dim exit' else .86
                old = Observation((0, 500, 16, 12), self.white, (.03, .02), (.67, center))
                car.observation = old
                field.tracks[1] = car
                field.serial = 1
                at = {'at horizon': 1., 'past horizon': 1.001}.get(case, 2.3)
                # At 120 ms the search radius is only 84 px. Use a contrasting fragment.
                distance = 120 if case == 'at cost limit' else 121
                colors = self.white
                if at < 2.:
                    distance, colors = 80, (0.,) * 9 + (.15, .85)
                chroma = {'coloured return': (.075, 0.), 'no tone': None, 'zero tone': (0., 0.)}.get(case, (.05, .02))
                other = Observation((distance - speed * .12, 500, 16, 12), colors, chroma, (.52, .64))
                self.assertEqual(car.score(at, other) > 1.5, case != 'at cost limit')
                field.update(at, [other], reviewed=() if case == 'trusted' else {1},
                             timed=() if case == 'untimed' else {1})
                self.assertIs(car.observation, old if case in reject else other)
                if case in reject:
                    self.assertIs(field.tracks[2].observation, other)

    @classmethod
    def path(cls, key, start, x, tone, count=40, step=10):
        def sample(i):
            colour = tone(i) if callable(tone) else tone
            return Observation((x + step * i, 30, 18, 10), cls.white, colour)

        initial = sample(0)
        track = Track(key, start, start, initial, initial.center)
        for i in range(1, count):
            track.update(start + i / 10, sample(i))
        return track

    def converging_cars(self, reverse=False, **options):
        field = Attendance()
        for at, boxes in _approach(**options):
            field.update(at, boxes[::-1] if reverse else boxes)
        dark, light = field.tracks.values()
        self.assertTrue(dark.confirmed)
        self.assertFalse(light.confirmed)
        return field, dark, light

    def test_dark_car_waits_for_its_own_box_while_a_lighter_car_is_being_confirmed(self):
        for reverse, length in product((False, True), (8, 11)):
            with self.subTest(reverse=reverse, length=length):
                field, dark, light = self.converging_cars(reverse)
                last = dark.observation
                evidence = light.signature, list(light.trail), light.hits
                # Both predictions fit. The confirmed car would normally take the box.
                for i in range(1, length + 1):
                    merged = _shell(156 + 2 * i, 106, .26, 47, 36)
                    field.update(1.3 + .02 * i, [merged])
                    self.assertIs(light.observation, merged)
                    self.assertIs(dark.observation, last)
                    self.assertEqual(dark.seen, 1.3)
                    self.assertEqual((light.signature, list(light.trail), light.hits), evidence)
                self.assertFalse(light.confirmed)
                for i in (length + 1, length + 2):
                    a = _shell(156 + 2 * i, 94, .62)
                    b = _shell(156 + 2 * i, 125, .14, 46, 25)
                    field.update(1.3 + .02 * i, [b, a] if reverse else [a, b])
                    self.assertIs(dark.observation, a)
                    self.assertIs(light.observation, b)
                self.assertTrue(light.confirmed)
                self.assertEqual(len(field.tracks), 2)

    def test_a_fresh_fragment_or_similar_paint_cannot_displace_the_confirmed_car(self):
        for options in (dict(first=10), dict(darkness=.22), dict(separation=80)):
            with self.subTest(options=options):
                field, dark, light = self.converging_cars(**options)
                box = _shell(158, 106, .26, 47, 36)
                field.update(1.32, [box])
                self.assertIs(dark.observation, box)
                self.assertEqual(light.seen, 1.3)

    def test_dark_fragment_cannot_restart_a_missing_light_car(self):
        field = Attendance()
        for i in range(15):
            field.update(i / 10, [_shell(10 * i, 100, .14)])
        car, = field.tracks.values()
        fragment = _shell(152, 100, .9, 10, 8)
        self.assertIsNotNone(car.score(1.5, fragment))
        self.assertIsNone(car.score(1.6, fragment))
        self.assertIsNotNone(car.score(1.6, _shell(152, 100, .14, 10, 8)))
        self.assertIsNotNone(car.score(1.6, _shell(152, 100, .9)))

    def test_an_already_missing_rival_cannot_start_a_merge_and_delay_confirmation(self):
        field, dark, light = self.converging_cars()
        # Only the new car was seen on the preceding frame, with no shared history.
        light.update(1.48, _shell(158, 116, .14, 46, 25))
        box = _shell(160, 116, .26, 47, 36)
        visible = field.update(1.50, [box])
        self.assertEqual(dark.seen, 1.3)
        self.assertIs(light.observation, box)
        self.assertIn(light, visible)

    def test_two_independent_detections_do_not_trigger_merge_protection(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                field, dark, light = self.converging_cars(reverse)
                a = _shell(158, 106, .26, 47, 36)
                b = _shell(158, 124, .14, 46, 25)
                field.update(1.32, [b, a] if reverse else [a, b])
                self.assertIs(dark.observation, a)
                self.assertIs(light.observation, b)

    def merged_field(self, rival):
        field = Attendance()
        field.tracks = {1: self.path(1, 0, 0, rival), 2: self.path(2, 0, 10, (-.21, -.11))}
        field.serial = 2
        field.update(3.92, [Observation((390, 26, 40, 17), self.white, (0., -.03))])
        self.assertEqual(field.tracks[2].seen, 3.92)
        return field

    def test_first_box_after_a_merge_does_not_steal_the_other_colour(self):
        for rival, expected in (((.2, .01), 1), (None, 2), ((-.21, -.11), 2)):
            with self.subTest(rival=rival):
                field = self.merged_field(rival)
                first = Observation((403, 30, 18, 10), self.white, (.14, .02))
                field.update(3.94, [first])
                self.assertIs(field.tracks[expected].observation, first)
                if expected == 1:
                    second = Observation((417, 30, 18, 10), self.white, (-.1, -.05))
                    field.update(3.96, [second, first])
                    self.assertIs(field.tracks[2].observation, second)
                    self.assertIs(field.tracks[1].observation, first)

    def test_distant_lane_prediction_does_not_hide_a_local_split(self):
        field = self.merged_field((.2, .01))
        distant = self.path(3, 0, -36, None)
        distant.velocity = (650., 0.)
        field.tracks[3] = distant
        field.serial = 3
        first = Observation((403, 30, 18, 10), self.white, (.14, .02))
        self.assertIsNotNone(distant.score(3.94, first))
        field.update(3.94, [first])
        self.assertIs(field.tracks[1].observation, first)

    def test_both_boxes_can_split_on_opposite_sides_of_the_prediction(self):
        for reverse in (False, True):
            field = self.merged_field((.2, .01))
            red = Observation((404, 30, 18, 10), self.white, (.14, .02))
            green = Observation((386, 30, 18, 10), self.white, (-.1, -.05))
            field.update(3.94, [green, red] if reverse else [red, green])
            self.assertIs(field.tracks[1].observation, red)
            self.assertIs(field.tracks[2].observation, green)

    def test_discovery_preserves_colour_below_the_saturation_threshold(self):
        detector = Discovery([])
        image = np.zeros((720, 1280, 3), np.uint8)
        for _ in range(9):
            detector.detect(image)
        image[100:110, 150:170] = (190, 200, 170)
        image[200:210, 150:170] = (200, 200, 200)
        tinted, plain = sorted(detector.detect(image), key=lambda o: o.center[1])
        self.assertEqual(tinted.palette, plain.palette)
        self.assertEqual(plain.chroma, (0., 0.))
        self.assertEqual(tinted.chroma, (-.15, -.05))

    def test_faint_return_uses_an_observed_lane_and_rejects_reverse_travel(self):
        old = self.path(1, 0, 0, (-.2, -.1))
        lane = self.path(2, 5, 600, (.3, 0.))
        arrival = self.path(3, 7, 650, (-.09, -.04), 12)
        self.assertFalse(resolve_returns({1: old}, {3: arrival})[0])
        self.assertEqual(resolve_returns({1: old, 2: lane}, {3: arrival}), ({3: 1}, set()))
        for rival in (self.path(3, 7, 800, (-.09, -.04), 12, -10),
                      self.path(3, 7, 650, None, 12),
                      self.path(3, 7, 650, (.25, 0.), 12),
                      self.path(3, 7, 650, lambda i: (-.2, .1 if i % 2 else -.3), 12)):
            self.assertFalse(resolve_returns({1: old, 2: lane}, {3: rival})[0])

    def test_similar_cars_veto_a_return_even_with_identical_white_histograms(self):
        old = self.path(1, 0, 0, (-.2, -.1))
        arrival = self.path(3, 7, 650, (-.09, -.04), 12)
        twin = self.path(2, 5, 600, (-.19, -.11))
        self.assertEqual(resolve_returns({1: old, 2: twin}, {3: arrival}), ({}, {3}))
        lane = self.path(2, 5, 600, (.3, 0.))
        other = self.path(4, 7, 740, (-.09, -.04), 12)
        self.assertEqual(resolve_returns({1: old, 2: lane}, {3: arrival, 4: other}), ({}, {3, 4}))
        # The proximity shortcut must also respect incompatible colour.
        wrong = self.path(3, 7, 390, (.3, 0.), 12)
        self.assertEqual(resolve_returns({1: old, 2: lane}, {3: wrong}), ({}, {3}))

    def test_protected_paint_allows_only_a_strong_continuation_in_the_same_direction(self):
        def yellow(x, blue, coverage=.5):
            palette = (0., 0., coverage) + (0.,) * 6 + (1. - coverage, 0.)
            return Observation((x, 30, 18, 10), palette, (0., blue))

        # A missing car has the same saturated paint as a car emerging from shade.
        for case in ('continuous', 'stale', 'weak', 'reversed', 'off prediction', 'short history'):
            with self.subTest(case=case):
                field = Attendance()
                for i in range(40):
                    field.update(i / 10, [yellow(10 * i, -.35)])
                count = 20 if case == 'short history' else 35
                for i in range(count):
                    field.update(4 + i / 10, [yellow(600 + 10 * i, .17 if case == 'reversed' else -.17)])
                lost, visible = field.tracks.values()
                gap = .08 if case == 'stale' else .02
                last = visible.seen
                x = visible.observation.box[0] + (15 if case == 'off prediction' else 100 * gap)
                sample = yellow(x, -.35, .2 if case == 'weak' else .5)
                field.update(visible.seen + gap, [sample])
                self.assertEqual(lost.seen, 3.9)
                if case == 'continuous':
                    self.assertIs(visible.observation, sample)
                    self.assertEqual(len(field.tracks), 2)
                else:
                    self.assertEqual(visible.seen, last)
                    self.assertIs(field.tracks[3].observation, sample)

    @staticmethod
    def orange(box, tone=(.51, -.13)):
        return Observation(box, (1.,) + (0.,) * 10, tone)

    def orange_approach(self, bright_samples=range(35, 41)):
        field = Attendance()
        # The missing car's colour is a better global match than the moving car's.
        for i in range(40):
            field.update(i / 10, [self.orange((10 * i, 600, 20, 35))])
        for i in range(41):
            tone = (.46, -.13) if i in bright_samples else (.31, -.09)
            field.update(4 + i / 10, [self.orange((240 + 10 * i, 43 + 4 * i, 20, 35), tone)])
        for i in range(1, 5):
            field.update(8 + i / 60, [self.orange((640, 203 + 15 * i, 20, 35), tone)])
        # One mixed box for three frames, then two equally plausible centres.
        mixed = (.5,) + (0.,) * 8 + (.33, .17)
        for i, box in enumerate([(641, 278, 47, 66), (643, 293, 64, 57), (648, 310, 79, 45)], 5):
            field.update(8 + i / 60, [Observation(box, mixed, (.25, -.07))])
        lost, moving = field.tracks.values()
        self.assertTrue(lost.confirmed and moving.confirmed)
        self.assertEqual(moving.seen, 8 + 7 / 60)
        return field, lost, moving

    def test_orange_stays_with_its_recent_paint_when_white_splits_away(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                field, lost, moving = self.orange_approach()
                for i, box in enumerate([(656, 324, 38, 34), (667, 338, 42, 31)]):
                    orange = self.orange(box)
                    white = Observation((699 + 20 * i, 340, 49, 20), (0.,) * 9 + (.56, .44), (.01, .01))
                    field.update(8 + (8 + i) / 60, [white, orange] if reverse else [orange, white])
                    self.assertIs(moving.observation, orange)
                    self.assertEqual(lost.seen, 3.9)

    def test_white_alone_cannot_inherit_orange_during_a_short_gap(self):
        field, lost, moving = self.orange_approach()
        before = moving.seen
        for i in range(3):
            white = Observation((699 + 20 * i, 340, 49, 20), (0.,) * 9 + (.56, .44), (.01, .01))
            field.update(8 + (8 + i) / 60, [white])
            self.assertEqual(moving.seen, before)
        orange = self.orange((697, 360, 44, 30))
        field.update(8 + 11 / 60, [orange])
        self.assertIs(moving.observation, orange)
        self.assertEqual(lost.seen, 3.9)

    def test_isolated_or_old_bright_samples_cannot_claim_a_missing_cars_paint(self):
        for samples in ((), (40,), range(29, 35)):
            with self.subTest(bright_samples=samples):
                field, lost, moving = self.orange_approach(samples)
                incoming = self.orange((656, 324, 38, 34))
                field.update(8 + 8 / 60, [incoming])
                self.assertEqual((lost.seen, moving.seen), (3.9, 8 + 7 / 60))
                self.assertIs(field.tracks[3].observation, incoming)

    def test_a_distant_bright_car_cannot_continue_a_dark_shell(self):
        # The last sample at the image edge can lose its tint. The previous
        # views still distinguish the dark body from the passing white car.
        cases = [
            (.117, (936, 326, 37, 18), (730, -168), (1123, 324, 23, 23),
             (.37, .16), .37, (.26,) + (0.,) * 6 + (.35, 0., .14, .25)),
            (.868, (0, 500, 9, 12), (-320, -124), (74, 555, 38, 20),
             (.20, .09), .39, (0.,) * 7 + (.35, 0., .25, .40)),
            (.918, (0, 501, 12, 12), (-855, -274), (33, 544, 12, 10),
             (.04, .02), .55, (0.,) * 9 + (.44, .56)),
        ]
        for gap, box, velocity, target, tone, light, palette in cases:
            with self.subTest(gap=gap):
                neutral = (0.,) * 9 + (.59, .41)
                old = Observation(box, palette, tone, (.4, light))
                car = Track(1, 0., 4., old, old.center, velocity, hits=40, confirmed=True,
                            signature=(0.,) * 7 + (.12, 0., .26, .62))
                at = car.seen + gap
                other = Observation(target, neutral, (.04, .02), (.4, .74))
                similar = Observation(target, neutral, other.chroma, old.markings)
                glare = Observation(box, neutral, other.chroma, other.markings)
                self.assertIsNotNone(car.score(at, similar))
                self.assertIsNotNone(car.score(at, glare))
                self.assertIsNone(car.score(at, other))
                car.signature = neutral
                self.assertIsNotNone(car.score(at, other))

    def test_a_rival_cannot_take_over_a_missing_cars_return(self):
        for count in (5, 15):
            scene = Attendance()
            old = self.path(1, 0, 0, (.3, .02))
            rival = self.path(2, 7, 600, (0., .02), count)
            scene.tracks = {1: old, 2: rival}
            scene.serial = 2
            last = rival.seen
            incoming = Observation((600 + count * 10, 30, 18, 10), self.white, (.29, .03))
            scene.update(last + .1, [incoming])
            self.assertEqual(rival.seen, last)
            self.assertEqual(scene.tracks[3].observation, incoming)
            self.assertFalse(scene.tracks[3].confirmed)

    def test_stale_prediction_rejects_an_adjacent_lane_but_allows_nearby_glare(self):
        car = self.path(1, 0, 0, (-.22, -.12))
        at = car.seen + .15
        # Both boxes fit the motion search radius and have identical histograms.
        other = Observation((480, 30, 18, 10), self.white, (-.03, .08))
        self.assertIsNone(car.score(at, other))
        self.assertIsNotNone(car.score(at, Observation(other.box, self.white, (-.2, -.09))))
        faded = Observation((404, 30, 18, 10), self.white, (.01, .01))
        self.assertIsNotNone(car.score(at, faded))


class LongLiveryTests(unittest.TestCase):
    @staticmethod
    def sample(x, white, light):
        palette = (0.,) * 9 + (white, 1. - white)
        marks = None if light is None else (light, light + .1)
        return Observation((x, 30, 22, 12), palette, (.02, .01), marks)

    def track(self, key, at, x, white, light, count=14, step=5):
        obs = self.sample(x, white, light)
        car = Track(key, at, at, obs, obs.center)
        for i in range(1, count):
            car.update(at + i / 10, self.sample(x + step * i, white, light))
        return car

    def setUp(self):
        self.old = {1: self.track(1, 0, 0, .8, .7), 2: self.track(2, 0, 160, .55, .5)}
        self.memory = {k: AppearanceMemory() for k in self.old}

    def advance(self, cars):
        for car in cars.values():
            obs = car.observation
            light = obs.markings[0] if obs.markings else None
            car.update(car.seen + .1, self.sample(obs.box[0] + 5, obs.palette[9], light))

    def resolve(self, cars):
        return resolve_returns(self.old, cars, memories=self.memory)[0]

    def pale_field(self):
        field = Attendance()
        field.tracks = {1: self.track(1, 0, 0, .8, .7, 41),
                        2: self.track(2, 0, 160, .55, .5, 41)}
        field.serial = 2
        self.old = field.tracks.copy()
        return field

    def local_field(self, conflict=False):
        # Both old cars passed through the same light at different times.
        # Their overall colours tie unless car 2 resembles the arrival elsewhere.
        for key, count, local, other in ((1, 51, (.8, .7), (.55, .5)), (2, 78, (.55, .5), (.8, .7))):
            away = other if conflict else (.65, .6)
            start = (key - 1) * 100
            car = self.old[key] = self.track(key, 0, start, *away, count=1)
            for i in range(1, count):
                x = start + i * 10
                car.update(i / 10, self.sample(x, *(local if 200 <= x <= 350 else away)))
        return self.track(3, 6.5, 200, .8, .7, 13, step=10)

    def test_local_body_match_needs_a_complete_winning_latest_view_of_every_rival(self):
        from src.domain.livery import body_match, local_body_match

        for last in (self.sample(330, .55, .5), self.sample(330, .8, None), self.sample(990, .8, .7)):
            incoming = self.local_field()
            roster = list(self.old.values())
            self.assertIsNone(body_match(incoming, roster))
            self.assertEqual(local_body_match(incoming, roster[::-1]), 1)
            incoming.update(7.8, last)
            self.assertIsNone(local_body_match(incoming, roster))
        incoming = self.local_field()
        off_lane = self.track(7, 0, 700, .2, .3)
        self.assertIsNone(local_body_match(incoming, [*self.old.values(), off_lane]))
        obs = self.sample(330, .8, .7)
        incoming.update(7.8, Observation((305, 30, 72, 12), obs.palette, obs.chroma, obs.markings))
        self.assertIsNone(local_body_match(incoming, list(self.old.values())))

    def test_local_body_match_counts_distinct_history_and_only_recent_complete_rows(self):
        from src.domain.livery import local_body_match

        rival = self.track(2, 0, 0, .55, .5, 40, step=10)
        for unique in (1, 5, 6):
            incoming = self.track(3, 6.5, 200, .8, .7, 9, step=5 if unique == 1 else 10)
            old = self.track(1, 0, 0, .8, .7, 20 + unique, step=10)
            # Even the last view is within 40 px, but a single old box cannot cast nine votes.
            self.assertEqual(local_body_match(incoming, [old, rival]), 1 if unique == 6 else None)
        for missing in (6, 7):
            incoming = self.local_field()
            for i in range(15):
                incoming.update(7.8 + i / 10, self.sample(200 + i * 10, .8, None if i < missing else .7))
            self.assertEqual(local_body_match(incoming, list(self.old.values())), 1 if missing == 6 else None)

    def test_single_pale_return_needs_three_new_local_votes_and_respects_a_visible_winner(self):
        from src.domain.livery import body_match, local_body_match

        for conflict in (False, True):
            with self.subTest(conflict=conflict):
                incoming = self.local_field(conflict)
                roster = list(self.old.values())
                self.assertEqual(body_match(incoming, roster), 2 if conflict else None)
                self.assertEqual(local_body_match(incoming, roster), 1)
                for i in range(3):
                    if i:
                        incoming.update((77 + i) / 10, self.sample(320 + 10 * i, .8, .7))
                        self.old[2].update(incoming.seen, self.sample(870 + 10 * i, .65, .6))
                    expected = ({3: 1}, set()) if i == 2 and not conflict else ({}, {3})
                    for _ in range(2):
                        self.assertEqual(resolve_returns(self.old, {3: incoming}, memories=self.memory), expected)

    def test_local_votes_require_the_recorded_direction_and_a_current_rival(self):
        for reverse in (False, True):
            incoming = self.local_field()
            if reverse:
                incoming = self.track(3, 6.5, 350, .8, .7, 13, step=-10)
            for i in range(4):
                if i:
                    x = 230 - 10 * i if reverse else 320 + 10 * i
                    incoming.update((77 + i) / 10, self.sample(x, .8, .7))
                    if reverse:
                        self.old[2].update(incoming.seen, self.sample(870 + 10 * i, .65, .6))
                self.assertEqual(resolve_returns(self.old, {3: incoming}, memories=self.memory), ({}, {3}))
                if reverse:
                    self.assertIsNone(incoming.body_confidence)

    def test_global_colour_alone_cannot_replace_a_missing_local_comparison(self):
        from src.domain.livery import body_match

        self.old = {1: self.track(1, 0, 0, .8, .7, 51, step=10),
                    2: self.track(2, 0, 400, .55, .5, 78, step=10)}
        incoming = self.track(3, 6.5, 200, .8, .7, 13, step=10)
        self.assertEqual(body_match(incoming, list(self.old.values())), 1)
        for _ in range(4):
            self.assertEqual(resolve_returns(self.old, {3: incoming}, memories=self.memory), ({}, {3}))
            self.advance({2: self.old[2], 3: incoming})

    def test_tiny_contrasting_fragment_cannot_steal_a_stale_pale_track(self):
        old = self.track(1, 0, 0, .8, .7, 41)
        fragment = Observation((210, 33, 10, 6), old.initial.palette, (.20, .01))
        self.assertIsNotNone(old.score(5., fragment))
        self.assertIsNone(old.score(5.5, fragment))
        self.assertIsNotNone(old.score(5.5, Observation(fragment.box, fragment.palette, old.tone)))
        self.assertIsNotNone(old.score(5.5, Observation((204, 30, 22, 12), fragment.palette, fragment.chroma)))
        field = Attendance()
        field.tracks, field.serial = {1: old}, 1
        field.update(5.5, [fragment])
        self.assertEqual(old.seen, 4.)
        self.assertIs(field.tracks[2].observation, fragment)

    def test_nearby_pale_return_cannot_inherit_a_stale_prediction_or_position(self):
        # Both cars were last seen at 4 s. This body is halfway between their profiles.
        for gap, x, prior in ((1., 200, 1), (1.5, 200, 1), (2., 360, 2)):
            with self.subTest(gap=gap, path='attendance'):
                field = self.pale_field()
                obs = self.sample(x, .675, .6)
                field.update(4 + gap, [obs])
                observed = [k for k, car in field.tracks.items() if car.observation is obs]
                self.assertEqual(observed, [prior] if gap == 1 else [3])
            with self.subTest(gap=gap, path='confirmation'):
                self.pale_field()
                cars = {3: self.track(3, 4 + gap, x, .675, .6)}
                for _ in range(4):
                    decision = resolve_returns(self.old, cars, memories=self.memory)
                    self.assertEqual(decision, ({3: prior}, set()) if gap == 1 else ({}, {3}))
                    self.advance(cars)

    def test_short_pale_pair_waits_for_both_third_votes(self):
        self.pale_field()
        for shift in (0., .12):
            with self.subTest(shift=shift):
                cars = {3: self.track(3, 5.5, 600, .55 - shift, .5 - shift),
                        4: self.track(4, 5.5, 820, .8 - shift, .7 - shift)}
                # The first car may already have a vote when its partner appears.
                self.assertFalse(self.resolve({3: cars[3]}))
                for _ in range(2):
                    self.advance(cars)
                    for _ in range(2):
                        self.assertFalse(self.resolve(cars))
                self.advance(cars)
                self.assertEqual(self.resolve(cars), {3: 2, 4: 1})

    def test_short_pale_pair_cannot_finish_on_a_stale_partner(self):
        self.pale_field()
        cars = {3: self.track(3, 5.5, 600, .55, .5), 4: self.track(4, 5.5, 820, .8, .7)}
        self.assertFalse(self.resolve(cars))
        self.advance(cars)
        self.assertFalse(self.resolve(cars))
        self.advance({3: cars[3]})
        self.assertEqual(resolve_returns(self.old, cars, memories=self.memory), ({}, {3, 4}))

    def test_short_pale_pair_keeps_ties_and_missing_marks_in_review(self):
        self.pale_field()
        for light in (.6, None):
            with self.subTest(light=light):
                cars = {3: self.track(3, 5.5, 200, .675, light),
                        4: self.track(4, 5.5, 360, .675, light)}
                for _ in range(4):
                    self.assertEqual(resolve_returns(self.old, cars, memories=self.memory), ({}, {3, 4}))
                    self.advance(cars)

    def test_just_over_two_seconds_still_allows_an_independent_pale_return(self):
        self.pale_field()
        cars = {3: self.track(3, 6.01, 600, .8, .7)}
        for expected in ({}, {}, {3: 1}):
            self.assertEqual(self.resolve(cars), expected)
            self.advance(cars)

    def test_pair_recovers_after_shared_lighting_shift_and_distinct_votes(self):
        for reverse in (True, False):
            cars = {3: self.track(3, 6, 600, .43, .38), 4: self.track(4, 6, 820, .68, .58)}
            if reverse:
                cars = dict(reversed(cars.items()))
            for _ in range(4):
                self.assertEqual(self.resolve(cars), {})
            self.advance(cars)
            self.assertEqual(self.resolve(cars), {})
            self.advance(cars)
            self.assertEqual(self.resolve(cars), {3: 2, 4: 1})

    def test_one_return_does_not_claim_absent_rival(self):
        cars = {3: self.track(3, 6, 600, .8, .7)}
        for _ in range(2):
            self.assertFalse(self.resolve(cars))
            self.advance(cars)
        self.assertEqual(self.resolve(cars), {3: 1})

    def test_competing_claims_unknowns_and_untrusted_history_abstain(self):
        for white, light in ((.8, .7), (.15, .2)):
            cars = {k: self.track(k, 6, k * 200, white, light) for k in (3, 4)}
            for _ in range(4):
                self.assertFalse(self.resolve(cars))
                self.advance(cars)
        del self.memory[1]
        cars = {3: self.track(3, 6, 600, .8, .7)}
        for _ in range(4):
            self.assertFalse(self.resolve(cars))
            self.advance(cars)

    def test_markings_include_dark_centers_even_when_paint_matches(self):
        from src.live.discovery import body_light
        solid = np.full((12, 20, 3), 220, np.uint8)
        stripe = solid.copy()
        stripe[3:9, 5:15] = 40
        whole, center = body_light(stripe)
        self.assertLess(center, whole)
        self.assertLess(whole, body_light(solid)[0])



class LiveryTests(unittest.TestCase):
    @staticmethod
    def path(key, start, x, red, count=12, width=18, step=10, tone=(.24, .02), markings=None):
        def sample(i):
            amount = red(i) if callable(red) else red
            palette = (amount,) + (0.,) * 8 + (1. - amount, 0.)
            box = (x + step * i, 30, width(i) if callable(width) else width, 10)
            return Observation(box, palette, tone, markings)

        initial = sample(0)
        track = Track(key, start, start, initial, initial.center)
        for i in range(1, count):
            track.update(start + i / 10, sample(i))
        return track

    def setUp(self):
        self.old = {1: self.path(1, 0, 0, .4, 50), 2: self.path(2, 0, 100, .6, 50)}
        self.new = {3: self.path(3, 8, 150, .6), 4: self.path(4, 8, 250, .4)}

    def test_similar_paint_has_two_independent_winners_in_either_order(self):
        for old in (self.old, dict(reversed(self.old.items()))):
            for new in (self.new, dict(reversed(self.new.items()))):
                self.assertEqual(resolve_returns(old, new), ({3: 2, 4: 1}, set()))

    @staticmethod
    def seed(path):
        return Track(path.key, path.first, path.first, path.initial, path.origin)

    def trusted_field(self):
        old, memories = {}, {}
        for key, path in self.old.items():
            car = old[key] = self.seed(path)
            memory = memories[key] = AppearanceMemory()
            for at, obs in list(path.trail)[1:]:
                car.update(at, obs)
                memory.observe(car, [obs])
        return old, memories

    def short_decisions(self, paths, *, drop=None, field=None, extra=None):
        """Replay actual observations, sampling confidence only with freshly measured positions."""
        old, memories = field or self.trusted_field()
        candidates = {path.key: self.seed(path) for path in paths}
        if extra is not None:
            candidates[extra.key] = extra
        for i in range(1, 16):
            if i == 11 and drop is not None:
                del candidates[drop]
            for path in paths:
                if path.key in candidates:
                    candidates[path.key].update(*path.trail[i])
            if i >= 10:
                yield resolve_returns(old, candidates, memories=memories)[0]

    def staggered_decisions(self, red=.6, *, x=220, empty=None, missing=None, resumed=True,
                            rival=False, start=6.6, drop=16, field=None, width=18):
        old, memories = field or self.trusted_field()
        del old[1]
        memories[3] = memories.pop(1)
        if empty is not None:
            memories[empty] = AppearanceMemory()
        if resumed:
            memories[3].resume()
        if missing is not None:
            del memories[missing]
        paths = [self.path(3, start, 110, .4, 16), self.path(4, start, x, red, 16, width)]
        if rival:
            paths.append(self.path(5, start, 330, .6, 16))
        tracks = {path.key: self.seed(path) for path in paths}
        old[3] = tracks[3]
        arrivals = {k: car for k, car in tracks.items() if k != 3}
        for i in range(1, 16):
            for path in paths:
                if path.key != 3 or i < drop:
                    tracks[path.key].update(*path.trail[i])
            if i > 10:
                yield resolve_returns(old, arrivals, memories=memories)

    def sparse_field(self, *, gap=4, tone=(.02, .24), count=12, anchor=True, red=.6):
        # Five isolated near-camera views, then a distant car beside another moving box.
        old, memories = self.trusted_field()
        path = self.path(2, 0, 100, red, 50, width=lambda i: 46 if i < 15 else 18)
        car = old[2] = self.seed(path)
        gallery = memories[2] = AppearanceMemory()
        for i, (at, obs) in enumerate(list(path.trail)[1:], 1):
            car.update(at, obs)
            x, y, w, h = obs.box
            neighbor = Observation((x + w + gap, y, 18, h), obs.palette, tone)
            if i < 15 and anchor:
                gallery.observe(car, [obs])
            elif i >= 50 - count:
                gallery.observe(car, [obs, neighbor])
            else:
                gallery.observe(car, [obs, Observation(obs.box)])
        return old, memories

    def test_separated_views_help_only_after_three_staggered_votes(self):
        field = self.sparse_field(count=7)
        gallery = field[1][2]
        self.assertEqual(len(gallery.samples(47, 0)), 5)
        self.assertFalse(gallery.samples(21, 0))
        pending = ({}, {4})
        votes = self.staggered_decisions(field=field)
        self.assertEqual([next(votes) for _ in range(3)], [pending, pending, ({4: 2}, set())])

    def test_nearest_views_need_the_same_winner_across_the_gallery(self):
        # Five of twelve views match the return exactly. The other seven are
        # outside the absolute error limit but must still separate the rivals.
        for rival, expected in ((.24, {4: 2}), (.4, {})):
            with self.subTest(rival=rival):
                self.old[1] = self.path(1, 0, 0, rival, 50)
                field = self.sparse_field(red=lambda i: .76 if i < 45 else .6)
                votes = self.staggered_decisions(field=field)
                self.assertEqual([links for links, _ in votes][:3], [{}, {}, expected])

    def test_separated_history_stays_bounded_and_frozen_after_a_return(self):
        old, memories = self.sparse_field(count=30)
        gallery = memories[2]
        samples = gallery.separated_samples(21, 0)
        self.assertEqual(len(samples), 12)
        self.assertFalse(gallery.samples(21, 0))
        gallery.resume()
        for at, obs in self.path(2, 5., 600, .55).trail:
            old[2].update(at, obs)
            neighbor = Observation((obs.box[0] + 22, 30, 18, 10), obs.palette, (.02, .24))
            gallery.observe(old[2], [obs, neighbor])
        self.assertEqual(gallery.separated_samples(21, 0), samples)
        self.assertFalse(gallery.samples(21, 0))

    def test_separated_views_cannot_override_contact_or_missing_evidence(self):
        for options in (dict(gap=-1), dict(gap=3), dict(tone=(.24, .02)), dict(tone=None),
                        dict(count=6), dict(anchor=False), dict(red=lambda i: .6 if i < 43 else .4)):
            with self.subTest(**options):
                votes = self.staggered_decisions(field=self.sparse_field(**options))
                self.assertEqual(list(votes), [({}, {4})] * 5)
        for options in (dict(empty=3), dict(missing=2), dict(drop=13), dict(rival=True),
                        dict(red=lambda i: .4 if i < 5 else .6)):
            with self.subTest(**options):
                votes = self.staggered_decisions(field=self.sparse_field(), **options)
                self.assertFalse(any(links for links, _ in votes))
        old, memories = self.sparse_field()
        memories[2].resume()
        votes = self.staggered_decisions(field=(old, memories))
        self.assertEqual(list(votes), [({}, {4})] * 5)

    def test_isolated_rival_can_veto_a_separated_match(self):
        old, memories = self.sparse_field()
        # The rival's isolated views tie the return. More recent, less isolated
        # samples cannot erase that ambiguity even after filling their bucket.
        path = self.path(1, 0, 0, lambda i: .6 if i < 20 else .4, 50)
        car = old[1] = self.seed(path)
        gallery = memories[1] = AppearanceMemory()
        for at, obs in list(path.trail)[1:]:
            car.update(at, obs)
            neighbor = Observation((obs.box[0] + 22, 30, 18, 10), obs.palette, (.02, .24))
            gallery.observe(car, [obs] if at < 2 else [obs, neighbor])
        self.assertEqual(len(gallery.samples(21, 0)), 10)
        votes = self.staggered_decisions(field=(old, memories))
        self.assertEqual(list(votes), [({}, {4})] * 5)

    def test_separated_return_rechecks_the_latest_view_even_at_a_different_scale(self):
        for wrong, width in ((.4, 18), (.4, 46), (.51, 18), (.8, 18)):
            with self.subTest(wrong=wrong, width=width):
                votes = self.staggered_decisions(field=self.sparse_field(),
                                                 red=lambda i: wrong if i == 13 else .6,
                                                 width=lambda i: width if i == 13 else 18)
                self.assertEqual(list(votes), [({}, {4})] * 5)

    def test_last_arrival_needs_its_own_evidence_against_both_trusted_galleries(self):
        def decisions(red, **options):
            return (links for links, _ in self.staggered_decisions(red, **options))

        valid = decisions(.6)
        self.assertEqual([next(valid) for _ in range(3)], [{}, {}, {4: 2}])
        # A one-second initial gap is too short, even after waiting for confirmation.
        for args in (dict(empty=2), dict(empty=3), dict(resumed=False), dict(rival=True), dict(start=5.9)):
            with self.subTest(**args):
                self.assertFalse(any(decisions(.6, **args)))
        for red in (.4, .5):
            with self.subTest(red=red):
                self.assertFalse(any(decisions(red)))

    def test_nearby_staggered_return_cannot_skip_review_or_the_three_votes(self):
        # Car 2 travelled through x=580, turned at 690 and was last seen at 590.
        self.old[2] = self.path(2, 0, 300, .6, 40)
        for sample in self.path(2, 4., 680, .6, 10, step=-10).trail:
            self.old[2].update(*sample)

        pending = ({}, {4})
        with self.subTest(case='strong'):
            votes = self.staggered_decisions(x=580)
            self.assertEqual([next(votes) for _ in range(3)], [pending, pending, ({4: 2}, set())])
        for args in (dict(red=.5), dict(empty=2), dict(empty=3), dict(missing=2),
                     dict(missing=3), dict(drop=11), dict(drop=12), dict(red=.5, start=7.0)):
            with self.subTest(**args):
                self.assertEqual(list(self.staggered_decisions(x=580, **args)), [pending] * 5)

        # Adding a third same-colour car must keep the tie under review.
        self.old[5] = self.path(5, 0, 800, .5, 77)
        self.assertEqual(list(self.staggered_decisions(.5, x=580)), [pending] * 5)

    def test_nearby_ordinary_rejoin_keeps_the_position_match(self):
        # A continuously visible rival and a brief loss remain ordinary position matches.
        for first, start in ((0., 6.6), (5.1, 5.8)):
            with self.subTest(first=first):
                old, memories = self.trusted_field()
                old[1] = self.path(1, first, 0, .4, round((start - first) * 10) + 11)
                if first:
                    memories[1].resume()
                arrival = self.path(4, start, 580, .6, 11)
                self.assertEqual(resolve_returns(old, {4: arrival}, memories=memories), ({4: 2}, set()))

    def test_weak_colour_history_cannot_block_a_distinct_nearby_return(self):
        for tone in (None, (.12, .05)):
            with self.subTest(tone=tone):
                field = Attendance()
                field.tracks = {1: self.path(1, 0, 0, .9, 50),
                                2: self.path(2, 0, 100, .15, 50, tone=tone)}
                field.serial = 2
                sample = self.path(3, 6.4, 502, .9, 1).initial
                field.update(6.4, [sample])
                self.assertIs(field.tracks[1].observation, sample)
                self.assertEqual(len(field.tracks), 2)

    def test_short_pair_needs_two_unique_routes_and_consistent_liveries(self):
        # The old tracks end at 4.9. Both candidates return after a 1.5 second gap.
        left = self.path(3, 6.4, 150, .6, 16)
        right = self.path(4, 6.4, 250, .4, 16)
        for paths in ([left, right], [right, left]):
            with self.subTest(order=[p.key for p in paths]):
                decisions = self.short_decisions(paths)
                self.assertEqual([next(decisions) for _ in range(3)], [{}, {}, {3: 2, 4: 1}])
        for reason, rival in (
                ('tie', self.path(4, 6.4, 250, .5, 16)),
                ('same winner', self.path(4, 6.4, 250, .6, 16)),
                ('reverse', self.path(4, 6.4, 350, .4, 16, step=-10)),
                ('unseen', self.path(4, 6.4, 800, .4, 16)),
                ('no chroma', self.path(4, 6.4, 250, .4, 16, tone=None))):
            with self.subTest(reason=reason):
                self.assertFalse(any(self.short_decisions([left, rival])))
        third = self.path(5, 6.4, 350, .6, 16)
        self.assertFalse(any(self.short_decisions([left, right, third])))

    def test_one_long_return_requires_agreement_against_both_lost_cars(self):
        light, dark = (.2, .2), (.8, .8)
        self.old = {1: self.path(1, 0, 0, .4, 50, markings=light),
                    2: self.path(2, 0, 100, .6, 50, markings=dark)}
        incoming = self.path(3, 8, 150, .6, 16, markings=dark)
        for reverse in (False, True):
            old, memories = self.trusted_field()
            if reverse:
                old = dict(reversed(old.items()))
            self.assertEqual(resolve_returns(old, {3: incoming}, memories=memories), ({3: 2}, set()))

        for reason in ('body', 'gallery', 'recent', 'resumed', 'contender', 'off route'):
            with self.subTest(reason=reason):
                old, memories = self.trusted_field()
                cars = {3: self.path(3, 8, 150, .6, 16, markings=light if reason == 'body' else dark)}
                if reason == 'gallery':
                    memories[1], memories[2] = memories[2], memories[1]
                if reason == 'recent':
                    old[2] = self.path(2, 0, 100, .4, 50, markings=dark)
                if reason == 'resumed':
                    memories[2].resume()
                if reason in ('contender', 'off route'):
                    x = 250 if reason == 'contender' else 800
                    cars[4] = self.path(4, 8, x, .6, 16, markings=dark)
                links, review = resolve_returns(old, cars, memories=memories)
                self.assertFalse(links)
                self.assertIn(3, review)

    def test_long_return_cannot_resume_on_old_votes_after_a_switch(self):
        light, dark = (.2, .2), (.8, .8)
        self.old = {1: self.path(1, 0, 0, .4, 50, markings=light),
                    2: self.path(2, 0, 100, .6, 50, markings=dark)}
        old, memories = self.trusted_field()
        first = self.path(3, 8, 150, .6, markings=dark)
        second = self.path(3, 8, 150, .4, markings=light)
        car = self.seed(first)
        for i in range(1, 11):
            car.update(*(first if i < 8 else second).trail[i])
            links, review = resolve_returns(old, {3: car}, memories=memories)
            self.assertFalse(links)
        self.assertTrue(car.confirmed)
        self.assertIn(3, review)

    def close_paint_pair(self, *, red=.6, marks=(.8, .8), recent=(.44, .52), start=6.4):
        # The isolated gallery is .40/.60. Recent red coverage differs by
        # only .08, too little for the ordinary paint-only match.
        _, memories = self.trusted_field()
        old = {1: self.path(1, 0, 0, recent[0], 50, markings=(.2, .2)),
               2: self.path(2, 0, 100, recent[1], 50, markings=(.8, .8))}
        paths = [self.path(3, start, 150, red, 16, markings=marks),
                 self.path(4, start, 250, .4, 16, markings=(.2, .2))]
        return paths, (old, memories)

    def test_close_paint_pair_needs_three_joint_votes_and_a_short_gap(self):
        for reverse in (False, True):
            paths, field = self.close_paint_pair()
            votes = self.short_decisions(paths[::-1] if reverse else paths, field=field)
            self.assertEqual([next(votes) for _ in range(3)], [{}, {}, {3: 2, 4: 1}])
        paths, field = self.close_paint_pair(start=8.)
        self.assertFalse(any(self.short_decisions(paths, field=field)))

    def test_close_paint_pair_requires_agreement_from_both_cars(self):
        for reason, options in (('no markings', dict(marks=None)),
                                ('wrong body', dict(marks=(.2, .2))),
                                ('recent tie', dict(recent=(.49, .51))),
                                ('recent reversal', dict(recent=(.52, .44))),
                                ('swapped galleries', {}), ('empty gallery', {})):
            with self.subTest(reason=reason):
                paths, (old, memories) = self.close_paint_pair(**options)
                if reason == 'swapped galleries':
                    memories[1], memories[2] = memories[2], memories[1]
                if reason == 'empty gallery':
                    memories[2] = AppearanceMemory()
                self.assertFalse(any(self.short_decisions(paths, field=(old, memories))))

    def test_close_paint_pair_rechecks_latest_view_before_both_can_resume(self):
        # At the third vote .51 still favours car 2 in recent views, but
        # ties in the gallery. With a brighter recent field .53 does the reverse.
        for latest, recent in ((.51, (.44, .52)), (.53, (.48, .56)), (.4, (.44, .52))):
            with self.subTest(latest=latest):
                paths, field = self.close_paint_pair(red=lambda i: latest if i == 12 else .6, recent=recent)
                votes = self.short_decisions(paths, field=field)
                self.assertEqual(list(votes), [{}] * 5 + [{3: 2, 4: 1}])

    def witnessed_pair(self, case):
        old, memories = self.trusted_field()
        # Only car 2 has seen its own return lane. Two other cars covered x=800..950.
        for key, x in ((5, 620), (6, 620 if case == 'duplicate' else 720)):
            old[key] = self.path(key, 0., x, 0., 50, tone=(-.24, .02))
            memories[key] = AppearanceMemory()
        if case == 'one witness':
            del old[6]
        if case == 'uncertain':
            old[6].uncertain = True
        if case == 'untrusted':
            del memories[6]
        if case == 'reverse':
            old[1] = self.path(1, 0., 960, .4, 50, step=-10)
        if case == 'gallery disagrees':
            memories[1], memories[2] = memories[2], memories[1]
        paths = [self.path(3, 6.4, 950 if case == 'both unseen' else 150, .6, 16),
                 self.path(4, 6.4, 800, .4, 16)]
        extra = None
        if case == 'third car':
            paths.append(self.path(7, 6.4, 350, .6, 16))
        if case in ('wobble', 'strong patch'):
            # Seven samples in 1.2 s, moving 20 px inside a 20.6 px diagonal.
            tone = (.09, 0.) if case == 'wobble' else (.11, 0.)
            extra = self.path(7, 6.2, 1200, .4, 1, tone=tone)
            for i, offset in enumerate((5, 12, 20, 13, 9, 1), 1):
                extra.update(6.2 + i / 5, Observation((1200 + offset, 30, 18, 10),
                                                       extra.initial.palette, tone))
        return self.short_decisions(paths, field=(old, memories), extra=extra)

    def test_short_pair_can_verify_one_unseen_lane_after_three_votes(self):
        for case in ('clear', 'wobble'):
            with self.subTest(case=case):
                decisions = self.witnessed_pair(case)
                self.assertEqual([next(decisions) for _ in range(3)], [{}, {}, {3: 2, 4: 1}])

    def test_geometry_witnesses_cannot_override_disputed_returns(self):
        for case in ('one witness', 'uncertain', 'duplicate', 'untrusted', 'gallery disagrees',
                     'reverse', 'both unseen', 'third car', 'strong patch'):
            with self.subTest(case=case):
                self.assertFalse(any(self.witnessed_pair(case)))

    def test_losing_a_partner_does_not_turn_a_dispute_into_a_solo_return(self):
        pair = [self.path(3, 6.4, 150, .6, 16), self.path(4, 6.4, 250, .4, 16)]
        for drop in (3, 4):
            with self.subTest(drop=drop):
                self.assertFalse(any(self.short_decisions(pair, drop=drop)))

    def test_livery_votes_must_beat_all_rivals_in_the_same_views(self):
        from src.domain.livery import livery_match

        self.old = {k: self.path(k, 0, 0, red, 24) for k, red in enumerate((.2, .5, .8), 1)}
        old, memories = self.trusted_field()
        low, middle, high = old.values()
        views = [.2] * 2 + [.5] * 5 + [.8] * 2
        mixed = self.path(4, 4, 150, views.__getitem__, len(views))

        # The middle livery wins 7/9 against each rival, but only 5/9 against both.
        for rival in (low, high):
            self.assertIs(livery_match(mixed, [middle, rival], 0, memories, trusted_only=True), middle)
        self.assertIsNone(livery_match(mixed, [low, middle, high], 0, memories, trusted_only=True))

    def test_earlier_views_resolve_another_gap_at_a_forgotten_scale(self):
        memories = {}
        for key, car in self.old.items():
            memory = memories[key] = AppearanceMemory()
            for i in range(20):
                box = (500 + i * 10, 30, 18, 10)
                view = Observation(box, car.observation.palette, car.observation.chroma)
                car.update(5 + i / 10, view)
                memory.observe(car, [view])
        # Both replacement tracks only saw the cars close to the camera.
        recent = {1: self.path(1, 0, 0, .4, 50, width=32),
                  2: self.path(2, 0, 100, .6, 50, width=32)}
        self.assertFalse(resolve_returns(recent, self.new)[0])
        self.assertFalse(resolve_returns(recent, self.new, memories={1: memories[1]})[0])
        self.assertEqual(resolve_returns(recent, self.new, memories=memories), ({3: 2, 4: 1}, set()))

    def test_gallery_keeps_isolated_views_and_preserves_the_first_anchor(self):
        car = self.old[1]
        memory = AppearanceMemory()
        for i in range(100):
            amount = .4 if not i else .5
            palette = (amount,) + (0.,) * 8 + (1. - amount, 0.)
            obs = Observation((500 + i * 10, 30, 18, 10), palette, (.24, .02))
            car.update(5 + i / 10, obs)
            memory.observe(car, [obs])
        learned = memory.samples(20, 0)
        self.assertEqual(len(learned), 12)
        self.assertEqual(learned[0][2], .4)
        for i in range(4):
            obs = Observation((1500 + 10 * i, 30, 18, 10), palette,
                              (.55, .08) if i == 0 else (.22, .01))
            car.update(15 + i / 10, obs)
            car.uncertain = i == 2
            car.confirmed = i != 3
            nearby = Observation((1512, 32, 10, 10))
            memory.observe(car, [obs, nearby] if i == 1 else [obs])
        self.assertEqual(memory.samples(20, 0), learned)
        self.assertFalse(memory.samples(50, 0))

    def test_return_confidence_needs_fresh_consistent_evidence(self):
        confidence = ReturnConfidence()
        for at, winner in [(1, 1), (1, 1), (1.1, 1), (1.2, None), (1.3, 1),
                           (1.4, 1), (1.5, 2), (1.6, 2), (2, 2), (2.1, 2)]:
            self.assertFalse(confidence.confirm(at, winner))
        self.assertTrue(confidence.confirm(2.2, 2))

    def test_quarantine_restarts_on_contact_and_rejects_another_livery(self):
        memory = AppearanceMemory()
        car = self.old[1]

        def feed(i, red, crowded=False):
            palette = (red,) + (0.,) * 8 + (1. - red, 0.)
            obs = Observation((500 + 10 * i, 30, 18, 10), palette, (.24, .02))
            car.update(5 + i / 10, obs)
            memory.observe(car, [obs, Observation(obs.box)] if crowded else [obs])

        for i in range(10):
            feed(i, .4)
        original = memory.samples(20, 0)
        memory.resume()
        for i in range(10, 16):
            feed(i, .7)
        for i in range(16, 22):
            feed(i, .41, crowded=i == 18)
        self.assertEqual(memory.samples(20, 0), original)
        feed(22, .41)
        self.assertEqual(memory.samples(20, 0)[-1][2], .41)

    def test_compare_similar_sizes_and_ignore_occasional_glare(self):
        # At larger scales the historical paint proportions reverse.
        for k, x, amount in [(1, 0, .4), (2, 100, .6)]:
            self.old[k] = self.path(k, 0, x, lambda i: amount if i < 16 else 1. - amount,
                                    50, width=lambda i: 18 if i < 16 else 40)
        self.new[3] = self.path(3, 8, 110, lambda i: .4 if i in (2, 9) else .6)
        self.new[4] = self.path(4, 8, 10, .4)
        self.assertEqual(resolve_returns(self.old, self.new), ({3: 2, 4: 1}, set()))

    def test_never_assign_the_second_car_by_elimination(self):
        for amount in (.4, .5, .8, lambda i: .6 if i < 7 else .4):
            self.new[3] = self.path(3, 8, 150, amount)
            self.assertEqual(resolve_returns(self.old, self.new), ({}, {3, 4}))
        self.old[2] = self.path(2, 0, 100, .4, 50)
        self.assertEqual(resolve_returns(self.old, self.new), ({}, {3, 4}))

    def test_losing_lane_support_does_not_remove_a_missing_livery_rival(self):
        # Both cars were visible together. Only one drove this particular lane.
        rival = self.path(2, 0, 600, .65, 50, tone=(.34, -.09))
        old = {1: self.old[1], 2: rival}
        ambiguous = self.path(3, 8, 150, .52)
        self.assertEqual(resolve_returns(old, {3: ambiguous}), ({}, {3}))
        clear = self.path(3, 8, 150, .4)
        self.assertEqual(resolve_returns(old, {3: clear}), ({3: 1}, set()))

    def test_no_pair_from_split_boxes_or_sequential_sightings(self):
        for start, x in [(0, 10), (5, 100)]:
            self.old[2] = self.path(2, start, x, .6, 50)
            new = {3: self.path(3, 13, 150, .6), 4: self.path(4, 13, 250, .4)}
            self.assertEqual(resolve_returns(self.old, new), ({}, {3, 4}))

    def test_reject_competition_missing_evidence_and_stale_returns(self):
        third = self.path(5, 8, 350, .6)
        self.assertFalse(resolve_returns(self.old, {**self.new, 5: third})[0])
        self.assertFalse(resolve_returns({**self.old, 5: third}, self.new)[0])
        for car in (self.path(3, 8, 248, .6), self.path(3, 7.9, 150, .6),
                    self.path(3, 8, 300, .6, step=-10), self.path(3, 8, 150, .6, count=6)):
            self.assertFalse(resolve_returns(self.old, {3: car, 4: self.new[4]})[0])
        self.old[1].uncertain = True
        self.assertFalse(resolve_returns(self.old, self.new)[0])
