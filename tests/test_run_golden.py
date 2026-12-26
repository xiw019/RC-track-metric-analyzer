"""Characterise recorded and Live Run results through the HTTP API before the storage rewrite.

Regenerate the recorded report digest after an intended change:
cd tests && PYTHONPATH=.. python -B test_run_golden.py update
"""
import csv
from datetime import date
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from httpx import HTTPStatusError
from httpx import HTTPStatusError

from browser_fixture import save_oval, seed
from run_fixture import publish_tracks, save_setup, saved_source
from dashboard_browser_fixture import seed_dashboard
from src.analysis.metrics import SUMMARY, car_summary
from src.domain.activity import ActivitySession
from src.domain.practice import Observation
from src.live.practice import Practice
from src.web.api import create_api
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore

GOLDEN = Path(__file__).with_name('golden_oval.json')
UPDATE = 'cd tests && PYTHONPATH=.. python -B test_run_golden.py update'
# The fixture laps the oval in 160 and then 175 frames at 20 fps, starting 12.5 frames before the gate.
FPS, LEAD, PERIODS = 20, 12.5, (160, 175)
LAPS = [frames / FPS for frames in PERIODS]
FINISH = [[160, 10], [160, 60]]
# The dashboard seed: (first sample, lap durations, shares the first car, review, closing reason).
STINTS = [(10.5, [3, 2], True, False, 'absent'), (1, [7], True, False, 'interrupted'),
          (4, [1], False, True, 'absent'), (6, [], False, False, 'absent')]


def serve(enter, root):
    """Start the desktop API on one library. Call again to model a restart."""
    with patch.dict(os.environ, RC_STUDIO_DATA=str(root)):
        app = create_api(serve_frontend=False)
    client = enter(TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)))
    return lambda path, **kwargs: client.request(kwargs.pop('method', 'GET'), '/api' + path,
                                                 **kwargs).raise_for_status()


def publish_recorded(root, get):
    """The only storage coupling for recorded results: link the oval, save its tracks and measure it."""
    asset, car, video = seed(root)
    session = get('/activities/import', method='POST',
                  json=dict(name='Oval practice', date='2026-12-17', asset_id=asset)).json()
    link = session['runs'][0]['sources'][0]['id']
    save_oval(RecordingStore(root), link, car, video)
    report = get(f'/videos/{link}/results').json()
    return session['id'], session['runs'][0]['id'], link, car, report


def publish_live(root, key, feed):
    """The only storage coupling for Live results: open a journal on a new Session and feed it."""
    workspace = ActivityWorkspace(RecordingStore(root))
    workspace.catalogue.save(ActivitySession(key, 'Live oval', date(2026, 12, 17)))
    store = PracticeStore(workspace, key)
    store.prepare()
    store.begin_run('all')
    engine = Practice(store, FINISH)
    for at, box in feed:
        engine.step(at, [Observation(tuple(box))])
    engine.close('stopped')


def digest(value, source):
    """Keep the shape, the ends of long lists and rounded numbers. Hide generated identifiers."""
    if isinstance(value, dict):
        return {key: '<generated>' if key in ('planeKey', 'image') else digest(item, source)
                for key, item in value.items()}
    if isinstance(value, list):
        if len(value) > 32:
            return dict(count=len(value), first=digest(value[0], source),
                        middle=digest(value[len(value) // 2], source), last=digest(value[-1], source))
        return [digest(item, source) for item in value]
    if isinstance(value, str):
        return value.replace(source, '<source>')
    return round(value, 6) if isinstance(value, float) else value


def durations(entry):
    return [lap['duration'] for lap in entry['laps']]


# The Run metrics contract. A client builds one panel against exactly these names.
METRICS = {'session_id', 'run_id', 'source', 'open', 'calibrated', 'track_detected', 'finish', 'lap_length',
           'cars', 'vehicles', 'laps'}
VEHICLE = {'vehicle_id', 'cars', *SUMMARY}
CAR = {'id', 'label', 'review', 'on_track', 'vehicle_id', 'vehicle', *SUMMARY}
LAP = {'id', 'car', 'number', 'duration', 'start', 'estimated', 'missed', 'sectors'}


def assert_contract(test, metrics):
    test.assertEqual(set(metrics), METRICS)
    test.assertEqual(set(metrics['finish']), {'placed', 'default'})
    for car in metrics['cars']:
        test.assertEqual(set(car), CAR)
    for vehicle in metrics['vehicles']:
        test.assertEqual(set(vehicle), VEHICLE)
    test.assertEqual(sorted(key for vehicle in metrics['vehicles'] for key in vehicle['cars']),
                     sorted(car['id'] for car in metrics['cars']))
    for lap in metrics['laps']:
        test.assertEqual(set(lap), LAP)
        test.assertIn(lap['car'], [car['id'] for car in metrics['cars']])


class RecordedGoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.get = staticmethod(serve(cls.enterClassContext, cls.root))
        cls.session, cls.run_id, cls.link, cls.car, cls.report = publish_recorded(cls.root, cls.get)

    def assert_laps(self, measured):
        # Linear interpolation across the curved gate passage stays within a tenth of a frame.
        self.assertEqual(len(measured), len(LAPS))
        for actual, expected in zip(measured, LAPS):
            self.assertAlmostEqual(actual, expected, delta=.1 / FPS)

    def test_run_result_and_standings_rows(self):
        result = self.get(f'/activities/{self.session}/runs/{self.run_id}/results').json()
        self.assertEqual((result['adopted'], result['publication']), (self.link, 'ready'))
        self.assertEqual([(r['id'], r['kind'], r['published']) for r in result['results']],
                         [(self.link, 'recording', True)])
        board = self.get(f'/activities/{self.session}/standings').json()
        self.assertEqual(board['pending'], [])
        entry, = board['entries']
        self.assertEqual((entry['run'], entry['name'], entry['review']), (self.run_id, 'Amber', True))
        self.assertEqual([lap['number'] for lap in entry['laps']], [1, 2])
        self.assert_laps(durations(entry))
        self.assertAlmostEqual(entry['laps'][0]['start'], LEAD / FPS)
        self.assertAlmostEqual(entry['laps'][-1]['end'], (LEAD + sum(PERIODS)) / FPS)

    def test_publication_stores_the_summary_sectors_and_lap_length(self):
        with ActivityWorkspace(RecordingStore(self.root)).catalogue.transaction() as db:
            (summary,), = db.execute('SELECT summary FROM analysis_track').fetchall()
            length, = db.execute('SELECT length FROM analysis').fetchone()
            laps = db.execute('SELECT duration, missed, sectors FROM lap ORDER BY number').fetchall()
        car, = self.report['cars']
        self.assertEqual(json.loads(summary), car['summary'])
        self.assertAlmostEqual(length, self.report['chrono']['length'])
        self.assert_laps([lap[0] for lap in laps])
        for duration, missed, sectors in laps:
            self.assertEqual(missed, 0)
            self.assertAlmostEqual(sum(json.loads(sectors)), duration, delta=.01)

    def test_a_lap_has_the_comparison_that_a_live_lap_has(self):
        base = f'/activities/{self.session}/runs/{self.run_id}/sources/{self.link}'
        report = self.get(base + '/report')
        pins = {name: report.headers[name] for name in ('X-RC-Tracks', 'X-RC-Setup')}
        first, second = (self.get(f"{base}/laps/{self.car['id']}/{n}", headers=pins).json() for n in (1, 2))
        chrono = report.json()['result']['chrono']
        for number, trace in ((1, first), (2, second)):
            aligned = trace['aligned']
            self.assertEqual({len(values) for values in (aligned['time'], *aligned['channels'].values())}, {201})
            self.assertAlmostEqual(aligned['length'], chrono['length'], delta=.05)
            self.assertAlmostEqual(aligned['time'][-1], LAPS[number - 1], delta=1 / FPS)
            expected = chrono['cars'][str(self.car['id'])]['laps'][str(number)]
            self.assertLess(max(abs(a - b) for a, b in zip(aligned['time'], expected['time'])), .05)
            self.assertEqual(len(aligned['braking']), len(expected['braking']))
            for own, other in zip(aligned['braking'], expected['braking']):
                self.assertAlmostEqual(own['start'], other['start'], delta=.05)
        self.assertEqual(first['image'], second['image'])
        picture = self.get(first['image'].removeprefix('/api'))
        self.assertEqual((picture.status_code, picture.headers['Content-Type']), (200, 'image/jpeg'))
        # The path lies on the picture.
        self.assertTrue(all(0 <= p[2] <= first['width'] and 0 <= p[3] <= first['height'] for p in first['points']))
        with self.assertRaisesRegex(HTTPStatusError, '404'):
            self.get(f'{base}/map/{"0" * 24}')

    def test_metrics_load_the_values_stored_at_publication(self):
        metrics = self.get(f'/activities/{self.session}/runs/{self.run_id}/metrics').json()
        assert_contract(self, metrics)
        self.assertEqual((metrics['source'], metrics['open'], metrics['calibrated']), (self.link, False, True))
        self.assertEqual(metrics['finish'], dict(placed=True, default=False))
        self.assertAlmostEqual(metrics['lap_length'], self.report['chrono']['length'])
        car, = metrics['cars']
        measured, = self.report['cars']
        self.assertEqual((car['label'], car['review'], car['on_track'], car['vehicle']), ('Amber', True, None, None))
        # The stored record is the summary of the report, and the standings carry the same record.
        self.assertEqual({name: car[name] for name in SUMMARY}, measured['summary'])
        entry, = self.get(f'/activities/{self.session}/standings').json()['entries']
        self.assertEqual((entry['id'], entry['summary']), (car['id'], measured['summary']))
        self.assertEqual((car['laps'], car['observed']), (2, 1))
        self.assertAlmostEqual(car['average'], sum(LAPS) / 2, delta=.1 / FPS)
        self.assertLessEqual(car['ideal'], car['best'])
        self.assertGreater(car['peak_speed'], car['average_speed'])
        self.assert_laps([lap['duration'] for lap in metrics['laps']])
        for lap, timed in zip(metrics['laps'], measured['laps'], strict=True):
            self.assertEqual((lap['car'], lap['number'], lap['estimated'], lap['missed']),
                             (car['id'], timed['lap_number'], False, 0))
            self.assertEqual((lap['start'], lap['duration']), (timed['start_time'], timed['lap_time']))
            self.assertAlmostEqual(sum(lap['sectors']), lap['duration'], delta=.01)
        self.assertEqual(self.get(f'/activities/{self.session}/runs/{self.run_id}/metrics',
                                  params=dict(source=self.link)).json(), metrics)
        # This Run has no Live capture, and another Session does not own it.
        for path, source in ((f'/activities/{self.session}/runs/{self.run_id}', 'live'),
                             (f"/activities/{'c' * 24}/runs/{self.run_id}", self.link)):
            with self.assertRaises(HTTPStatusError) as missing:
                self.get(path + '/metrics', params=dict(source=source))
            self.assertEqual(missing.exception.response.status_code, 404)

    def test_report_measures_the_fixture_in_metres(self):
        car, = self.report['cars']
        self.assert_laps([lap['lap_time'] for lap in car['laps']])
        self.assertEqual([s['frame'] for s in car['samples']], list(range(390)))
        # The marked 300 by 160 pixel plane is 6 by 3.2 metres.
        points = [(s['x'] * .02, s['y'] * .02) for s in self.car['samples']]
        length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
        self.assertAlmostEqual(car['summary']['distance'], length, delta=.01 * length)

    def test_exports_repeat_the_displayed_report(self):
        exported = self.get(f'/videos/{self.link}/export/json').json()
        self.assertEqual(exported, self.report)
        rows = list(csv.DictReader(io.StringIO(self.get(f'/videos/{self.link}/export/csv').text)))
        self.assertEqual([int(row['frame']) for row in rows], list(range(390)))
        self.assertEqual({row['car_name'] for row in rows}, {'Amber'})
        # A crossing belongs to the lap it starts, so each lap owns one row per frame of its period.
        for number, frames in enumerate(PERIODS, 1):
            lap = [row for row in rows if row['lap_number'] == str(number)]
            self.assertEqual(len(lap), frames)
            self.assertEqual(int(lap[0]['frame']), math.ceil(LEAD + sum(PERIODS[:number - 1])))
            self.assertAlmostEqual(float(lap[0]['lap_time_s']), LAPS[number - 1], delta=.1 / FPS)
        self.assertEqual(sum(not row['lap_number'] for row in rows), 390 - sum(PERIODS))

    def snapshot(self):
        text = self.get(f'/videos/{self.link}/export/csv').text
        rows = [[float(cell) if cell.lstrip('-')[:1].isdigit() else cell for cell in row]
                for row in csv.reader(io.StringIO(text))]
        return json.loads(json.dumps(digest(dict(report=self.report, csv=rows), self.link)))

    def assert_close(self, actual, expected, path='report'):
        hint = f'{path} changed. Review, then regenerate with: {UPDATE}'
        if isinstance(expected, float) and isinstance(actual, (int, float)):
            self.assertAlmostEqual(actual, expected, delta=1e-5, msg=hint)
        elif isinstance(expected, dict) and isinstance(actual, dict):
            self.assertEqual(sorted(actual), sorted(expected), hint)
            for key, item in expected.items():
                self.assert_close(actual[key], item, f'{path}.{key}')
        elif isinstance(expected, list) and isinstance(actual, list):
            self.assertEqual(len(actual), len(expected), hint)
            for index, item in enumerate(expected):
                self.assert_close(actual[index], item, f'{path}[{index}]')
        else:
            self.assertEqual(actual, expected, hint)

    def test_report_and_csv_match_the_reviewed_digest(self):
        self.assert_close(self.snapshot(), json.loads(GOLDEN.read_text(encoding='utf8')))


class LostCarTests(unittest.TestCase):
    def test_a_lap_with_a_long_loss_has_no_time_and_counts_nowhere(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            get = serve(self.enterContext, root)
            session, run, link, _, _ = publish_recorded(root, get)
            store = RecordingStore(root)
            tracks = saved_source(store, link).read_tracks()
            samples = tracks['cars'][0]['samples']
            # Lose the car for half a second inside the first lap, which is the faster one.
            for row in samples[60:70]:
                row.update(observed=False, state='lost')
            publish_tracks(store, link, tracks)
            metrics = get(f'/activities/{session}/runs/{run}/metrics').json()
            assert_contract(self, metrics)
            first, second = metrics['laps']
            self.assertEqual((first['number'], first['duration'], first['missed'], first['sectors']), (1, None, 10, None))
            self.assertAlmostEqual(second['duration'], LAPS[1], delta=.1 / FPS)
            car, = metrics['cars']
            self.assertEqual((car['laps'], car['best'], car['average'], car['last']), (1, *[second['duration']]*3))
            board = get(f'/activities/{session}/standings').json()
            self.assertEqual([lap['number'] for lap in board['entries'][0]['laps']], [2])
            report = get(f'/videos/{link}/results').json()['cars'][0]
            self.assertEqual([lap['lap_time'] is None for lap in report['laps']], [True, False])
            rows = get(f'/videos/{link}/export/csv').text.splitlines()
            self.assertIn(',1,,1,0,', rows[65])


class DefaultLineTests(unittest.TestCase):
    def test_a_recording_without_a_line_is_timed_from_a_stored_default_until_the_driver_draws_one(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        get = serve(self.enterContext, root)
        asset, car, video = seed(root)
        session = get('/activities/import', method='POST',
                      json=dict(name='Oval practice', date='2026-12-17', asset_id=asset)).json()
        run, link = session['runs'][0]['id'], session['runs'][0]['sources'][0]['id']
        store = RecordingStore(root)
        plane = dict(points=[[10, 10], [310, 10], [310, 170], [10, 170]], width=6, height=3.2)
        save_setup(store, link, calibration=dict(plane, finish=[]))
        publish_tracks(store, link,
                       dict(video=dict(video, id=link), start_frame=0, end_frame=video['frames'] - 1, cars=[car]))
        url = f"/activities/{session['id']}/runs/{run}/metrics"

        def stored():
            with ActivityWorkspace(store).catalogue.transaction() as db:
                return db.execute('SELECT finish FROM analysis').fetchone()[0]

        metrics = get(url).json()
        self.assertEqual(metrics['finish'], dict(placed=True, default=True))
        report = get(f'/videos/{link}/results').json()
        finish = report['finish']
        self.assertEqual(json.loads(stored()), finish)
        self.assertEqual((finish['placed'], finish['default'], finish['frame']), (True, True, 0))
        # The ellipse has no straight. The line crosses its flatter lower half, on the floor and in the picture.
        for x, y in finish['line']:
            self.assertTrue(90 < x < 230 and 110 < y < 170, (x, y))
        for (x, y), (wx, wy) in zip(finish['line'], finish['world']):
            self.assertAlmostEqual(wx - 7, (x - 10) * .02, places=4)
            self.assertAlmostEqual(wy - 13.4, (y - 10) * .02, places=4)
        # The map keeps the line of the driver, which the finish editor starts from.
        self.assertEqual(report['bird']['finish'], [])
        # One full lap fits between two passes of that line. It mixes the two periods of the fixture.
        lap, = metrics['laps']
        self.assertTrue(LAPS[0] < lap['duration'] < LAPS[1])
        self.assertEqual(metrics['cars'][0]['laps'], 1)
        self.assertEqual(report['calibration']['finish'], [])
        # The stored summary holds the peak. A single sample can exceed it.
        peak = metrics['cars'][0]['peak_speed']
        self.assertEqual(report['cars'][0]['summary']['peak_speed'], peak)
        self.assertGreater(max(s['speed'] for s in report['cars'][0]['samples'] if s['speed'] is not None), peak)

        save_setup(store, link, calibration=dict(plane, finish=FINISH))
        metrics = get(url).json()
        self.assertEqual(metrics['finish'], dict(placed=True, default=False))
        self.assertIsNone(stored())
        self.assertEqual(len(metrics['laps']), 2)
        for lap, expected in zip(metrics['laps'], LAPS):
            self.assertAlmostEqual(lap['duration'], expected, delta=.1 / FPS)
        self.assertFalse(get(f'/videos/{link}/results').json()['finish']['default'])


class LiveGoldenTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_journal_standings_and_laps_survive_a_restart(self):
        seed_dashboard(self.root)
        replies = []
        for _ in range(2):
            get = serve(self.enterContext, self.root)
            session, = get('/activities').json()
            board = get(f"/activities/{session['id']}/standings").json()
            recent = get(f"/practice/{session['id']}/laps").json()
            runs = [get(f"/activities/{session['id']}/runs/{run['id']}/metrics").json() for run in session['runs']]
            replies.append((session, board, recent, runs))
        self.assertEqual(replies[0], replies[1])
        session, board, recent, runs = replies[1]
        self.assertEqual(board['pending'], [])
        entries = board['entries']
        self.assertEqual([e['run'] for e in entries], [run['id'] for run in session['runs']])
        first = entries[0]['vehicle_id']
        for entry, (start, laps, shared, review, reason) in zip(entries, STINTS, strict=True):
            self.assertEqual((durations(entry), entry['review'], entry['reason']), (laps, review, reason))
            self.assertEqual([lap['number'] for lap in entry['laps']], list(range(1, len(laps) + 1)))
            self.assertEqual([lap['at'] for lap in entry['laps']],
                             [start + sum(laps[:n + 1]) for n in range(len(laps))])
            self.assertEqual(entry['vehicle_id'] == first, shared)
        self.assertEqual(len({e['vehicle_id'] for e in entries}), 3)
        # The first car drove two Stints. Its Session values join their laps and keep the clean average.
        shared = [laps for _, laps, same, *_ in STINTS if same]
        joined = car_summary([lap for laps in shared for lap in laps])
        vehicle = board['vehicles'][0]
        self.assertEqual((vehicle['vehicle_id'], vehicle['cars']), (first, [e['id'] for e in entries[:2]]))
        self.assertEqual({name: vehicle[name] for name in SUMMARY[:5]}, {name: joined[name] for name in SUMMARY[:5]})
        self.assertEqual((vehicle['laps'], vehicle['best'], vehicle['average']), (3, 2, 2.5))
        self.assertEqual([v['laps'] for v in board['vehicles']], [3, 1, 0])
        # Recent laps are newest first in commit order. Each Run page lists its own laps oldest first.
        committed = [(run['id'], start, number, lap) for run, (start, laps, *_) in zip(session['runs'], STINTS)
                     for number, lap in enumerate(laps, 1)]
        self.assertEqual([(lap['run'], lap['started'], lap['number'], lap['duration']) for lap in recent['laps']],
                         committed[::-1])
        self.assertFalse(recent['more'])
        self.assertEqual([[lap['duration'] for lap in run['laps']] for run in runs], [s[1] for s in STINTS])
        # Each crossing stored the Stint's summary. The metrics read loads it and measures nothing.
        for run, metrics, entry, (start, laps, *_) in zip(session['runs'], runs, entries, STINTS, strict=True):
            # A Run filter on the dashboard reads the same vehicle record as the Run itself.
            self.assertEqual(board['run_vehicles'][run['id']], metrics['vehicles'])
            assert_contract(self, metrics)
            self.assertEqual((metrics['source'], metrics['open'], metrics['calibrated'], metrics['lap_length']),
                             ('live', False, False, None))
            car, = metrics['cars']
            self.assertEqual({name: car[name] for name in SUMMARY}, car_summary(laps))
            self.assertEqual(entry['summary'], car_summary(laps))
            self.assertEqual((car['id'], car['on_track'], car['review']), (entry['id'], False, entry['review']))
            self.assertEqual([(lap['number'], lap['duration'], lap['start'], lap['estimated'], lap['missed'],
                               lap['sectors']) for lap in metrics['laps']],
                             # The fixture saves one position per second, too few to observe a frame.
                             [(n + 1, lap, start + sum(laps[:n]), False, lap, None) for n, lap in enumerate(laps)])


class ParityTests(unittest.TestCase):
    def test_live_and_recorded_clocks_agree_on_one_trajectory(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        get = serve(self.enterContext, root)
        session, _, _, car, _ = publish_recorded(root, get)
        key = 'b' * 24
        publish_live(root, key, ((s['frame'] / FPS, s['bbox']) for s in car['samples']))
        recorded, = get(f'/activities/{session}/standings').json()['entries']
        live, = get(f'/activities/{key}/standings').json()['entries']
        self.assertEqual(len(durations(live)), len(durations(recorded)))
        for a, b, expected in zip(durations(live), durations(recorded), LAPS, strict=True):
            self.assertAlmostEqual(a, b, delta=1 / FPS)
            self.assertAlmostEqual(a, expected, delta=1 / FPS)
        # One contract for both inputs. The capture is still open, and it has laps but no floor scale.
        measured = get(f"/activities/{session}/runs/{recorded['run']}/metrics").json()
        timed = get(f"/activities/{key}/runs/{live['run']}/metrics").json()
        assert_contract(self, timed)
        self.assertEqual((timed['open'], measured['open']), (True, False))
        (a,), (b,) = timed['cars'], measured['cars']
        self.assertEqual(a['laps'], b['laps'])
        for name in ('last', 'best', 'average'):
            self.assertAlmostEqual(a[name], b[name], delta=1 / FPS)
        self.assertEqual([a[name] for name in SUMMARY[5:]], [None] * 5 + [1.])
        for x, y in zip(timed['laps'], measured['laps'], strict=True):
            self.assertAlmostEqual(x['start'], y['start'], delta=1 / FPS)


if __name__ == '__main__':
    if sys.argv[1:] == ['update']:
        RecordedGoldenTests.setUpClass()
        GOLDEN.write_text(json.dumps(RecordedGoldenTests().snapshot(), indent=1) + '\n', encoding='utf8')
        RecordedGoldenTests.doClassCleanups()
    else:
        unittest.main()
