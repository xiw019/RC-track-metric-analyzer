"""Lap timing in video time, independent of per-frame speed estimation."""
import csv
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from run_fixture import RunClient, act_as, publish_tracks, save_setup

from src.analysis.timing import LIVE, Clock, Policy, default_finish, session_laps
from src.web.api import create_api
from src.web.measurements import analyse, matrix_for
from src.web.schemas import Calibration, TimingLine


GATE = ((20., 20.), (30., 20.))


def fastest(car):
    return min(car['laps'], key=lambda lap: lap['lap_time'])


def circuit():
    # Pass the finite gate on frames 3, 43 and 73. The return side of the loop
    # crosses the infinite line outside the segment. The second lap is faster.
    rows = []
    for frame in range(85):
        turn = (frame - 3) / 40 if frame < 43 else (frame - 43) / 30
        angle = math.tau * turn
        x, y = 15 + 10*math.cos(angle), 20 + 10*math.sin(angle)
        rows.append(dict(frame=frame, x=x, y=y, world=[x,y], observed=True, state='tracked'))
    return rows


def gate_calibration():
    return Calibration(points=[(0,0),(50,0),(50,50),(0,50)], width=5, height=5, finish=GATE)


class TimingTests(unittest.TestCase):
    def test_perspective_calibration_preserves_corner_order_scale_and_speed(self):
        cal = Calibration(points=[(20,10), (80,20), (90,60), (10,70)], width=4, height=2)
        corners = cv2.perspectiveTransform(np.float64([cal.points]), matrix_for(cal))[0]
        np.testing.assert_allclose(corners, [[800,1400], [1200,1400], [1200,1600], [800,1600]],
                                   rtol=0, atol=1e-6)
        rows = [dict(frame=i, x=x, y=y, observed=True) for i, (x, y) in enumerate(cal.points)]
        car, = analyse(dict(video=dict(fps=2), cars=[dict(id=1, samples=rows)]), cal)['cars']
        self.assertAlmostEqual(car['summary']['distance'], 10.)
        self.assertAlmostEqual(car['samples'][1]['speed'], 28.8)  # 4 metres in half a second.
        with self.assertRaisesRegex(ValueError, 'four distinct corners'):
            matrix_for(Calibration(points=[(0,0), (1,1), (2,2), (3,3)], width=4, height=2))
        with patch.object(cv2, 'getPerspectiveTransform', return_value=np.zeros((3, 3))):
            with self.assertRaisesRegex(ValueError, 'singular'):
                matrix_for(cal)

    def test_overhead_line_updates_both_cars_without_retracking_or_realigning(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            user = root/'users'/'driver'
            (user/'videos').mkdir(parents=True)
            video = user/'videos'/'test.avi'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 30, (100, 80))
            for _ in range(85):
                writer.write(np.full((80,100,3), 80, np.uint8))
            writer.release()
            with RunClient(create_api(root, serve_frontend=False), root) as client:
                act_as(client.app, 'driver')
                video_id = client.import_run()
                url = f'/api/videos/{video_id}'
                endpoint = url + '/calibration/finish'
                self.assertEqual(client.get(url+'/overhead').status_code, 422)
                cal = gate_calibration().model_dump()
                cal.update(finish=[], reference=7, drive_mask=dict(outer=[[0,0],[5,0],[5,5],[0,5]]))
                self.assertEqual(client.put(url+'/calibration', json=cal).status_code, 200)
                preview = client.get(url+'/overhead').json()
                raw = dict(video=dict(id=video_id, fps=30), start_frame=0, end_frame=84,
                           cars=[dict(id=1, samples=circuit()), dict(id=6, samples=circuit()[:60])])
                analysis = publish_tracks(client.store, 'driver', video_id, raw)
                tracks = client.links[video_id].tracks_file(analysis)
                original = client.get(url+'/results').json()
                view = original['bird']
                self.assertEqual(view['planeKey'], preview['planeKey'])
                # (25,20) on the image is the midpoint of the proposed line.
                x, y = original['cars'][0]['samples'][3]['world']
                body = dict(plane_key=view['planeKey'], finish=[[x-.5, y],[x+.5, y]])
                with patch('src.core.bird.align_frames', side_effect=AssertionError):
                    saved = client.put(endpoint, json=body)
                    self.assertEqual(saved.status_code, 200, saved.text)
                    self.assertEqual(saved.json()['finish_reference'], 7)
                    np.testing.assert_allclose(saved.json()['finish'], GATE, atol=.001)
                    self.assertTrue(saved.json()['drive_mask'])
                    result = client.get(url+'/results').json()
                    self.assertEqual(view['image'], result['bird']['image'])
                    self.assertEqual([len(c['laps']) for c in result['cars']], [2,1])
                    self.assertEqual([fastest(c)['lap_number'] for c in result['cars']], [2,1])
                    for bad in ([[x,y]], [[x,y],[x,y]], [[x,y],[x+100,y]]):
                        self.assertEqual(client.put(endpoint, json=body | dict(finish=bad)).status_code, 422)
                    self.assertEqual(client.get(url).json()['calibration'], saved.json())
                    self.assertEqual(client.put(endpoint, json=body | dict(finish=[])).status_code, 200)
                    empty = client.get(url+'/results').json()
                    self.assertEqual([c['laps'] for c in empty['cars']], [[],[]])
                self.assertEqual(json.loads(tracks.read_text()), raw)
                self.assertEqual(client.put(url+'/calibration', json=cal | dict(width=3)).status_code, 200)
                self.assertEqual(client.put(endpoint, json=body).status_code, 409)
                self.assertEqual(client.get(url).json()['calibration']['finish'], [])

    def test_fixed_camera_line_survives_reload_without_making_up_a_scale(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            user = root/'users'/'driver'
            (user/'videos').mkdir(parents=True)
            (user/'videos'/'test.mp4').touch()
            meta = dict(width=100, height=80, fps=30, frames=85)
            with RunClient(create_api(root, serve_frontend=False), root) as client, patch('src.web.services.media.video_metadata', return_value=meta):
                act_as(client.app, 'driver')
                video_id = client.import_run()
                url = f'/api/videos/{video_id}'
                sample = circuit()
                sample[20].update(observed=False, state='predicted')
                raw = dict(video=dict(meta, id=video_id), start_frame=0, end_frame=84,
                           cars=[dict(id=1, samples=sample), dict(id=6, samples=circuit()[:60])])
                tracks = client.links[video_id].tracks_file(publish_tracks(client.store, 'driver', video_id, raw))
                gate = dict(finish=[list(point) for point in GATE], finish_reference=7)
                for changes in [dict(finish_reference=85), dict(finish=[[5,5]]),
                                dict(finish=[[2,2],[2,2]]), dict(finish=[[1,1],[100,10]])]:
                    self.assertEqual(client.put(url+'/timing', json=gate | changes).status_code, 422)
                self.assertEqual(client.put(url+'/timing', json=gate).json(), gate)
                with patch('src.web.routes.recordings.camera_info', return_value=None):
                    self.assertEqual(client.get(url).json()['timing'], gate)
                result = client.get(url+'/results').json()
                self.assertIsNone(result['calibration'])
                self.assertEqual(result['timing'], gate)
                self.assertEqual([len(c['laps']) for c in result['cars']], [2, 1])
                session = client.links[video_id].source.session_id
                board = client.get(f'/api/activities/{session}/standings').raise_for_status().json()
                self.assertEqual([(row['name'], len(row['laps'])) for row in board['entries']],
                                 [('#1', 2), ('#6', 1)])
                self.assertEqual([fastest(c)['lap_number'] for c in result['cars']], [2, 1])
                self.assertIsNone(result['cars'][0]['summary']['distance'])
                self.assertTrue(all(s['speed'] is None for c in result['cars'] for s in c['samples']))
                self.assertEqual(client.put(url+'/timing', json={'finish': []}).status_code, 200)
                self.assertFalse(client.get(url+'/results').json()['cars'][0]['laps'])
                self.assertEqual(json.loads(tracks.read_text()), raw)
                save_setup(client.store, 'driver', video_id, calibration=gate_calibration())
                self.assertEqual(client.put(url+'/timing', json=gate).status_code, 409)

    def test_subframe_timestamps_and_video_frame_indices(self):
        points = [(10,25,17),(11,25,21),(12,31,22),(13,31,19),(14,25,19),(15,25,24)]
        rows = [dict(frame=frame, x=x, y=y, observed=True) for frame, x, y in points]
        lap, = session_laps(rows, 10, GATE, world=False, policy=Policy(minimum=1, gap=1, lost=99, lock=False))
        self.assertEqual((lap.start_frame, lap.end_frame), (11,15))
        self.assertEqual((lap.traj_start_idx, lap.traj_end_idx), (1,5))
        self.assertAlmostEqual(lap.start_time, 1.075)
        self.assertAlmostEqual(lap.end_time, 1.42)
        self.assertAlmostEqual(lap.lap_time, .345)
        self.assertFalse(lap.has_gaps)

    def test_exact_crossings_use_ground_coordinates_and_preserve_indices(self):
        rows = circuit()
        for row in rows:
            row['x'] = 0
        self.assertFalse(session_laps(rows, 30, GATE[::-1], world=False))
        rows[20].update(observed=False, state='predicted')
        del rows[21]
        first, second = session_laps(rows, 30, GATE, world=True)
        self.assertEqual((first.start_frame, first.end_frame, second.end_frame), (3,43,73))
        self.assertEqual((first.traj_start_idx, first.traj_end_idx), (3,42))
        self.assertTrue(first.has_gaps)
        self.assertFalse(first.estimated)
        self.assertEqual(first.missing_frames, 2)
        self.assertFalse(second.has_gaps)
        self.assertAlmostEqual(first.lap_time, 40/30)
        self.assertAlmostEqual(second.lap_time, 1.)

    def test_gate_dropout_estimates_one_pass_for_both_neighboring_laps(self):
        for state in ('predicted','lost','candidate','unaligned'):
            with self.subTest(state=state):
                rows = circuit()
                rows[43].update(state=state, observed=state=='unaligned', world=None)
                first, second = session_laps(rows, 30, GATE, world=True)
                self.assertTrue(first.estimated and first.end_estimated and first.has_gaps)
                self.assertTrue(second.estimated and second.start_estimated and second.has_gaps)
                self.assertFalse(first.start_estimated or second.end_estimated)
                self.assertEqual(first.end_time, second.start_time)
                self.assertEqual(first.missing_frames + second.missing_frames, 1)
                fraction = (20 - rows[42]['y']) / (rows[44]['y'] - rows[42]['y'])
                self.assertAlmostEqual(first.end_time, (42 + 2*fraction)/30)
                self.assertAlmostEqual(first.lap_time + second.lap_time, 70/30)

    def test_long_gaps_interpolate_only_with_two_anchors(self):
        rows = circuit()
        for i in range(37, 47):
            rows[i].update(observed=False, state='lost', x=0, y=0, world=None)
        first, second = session_laps(rows, 30, GATE, world=True)
        expected = 36 + 11 * (20 - rows[36]['y']) / (rows[47]['y'] - rows[36]['y'])
        self.assertTrue(first.end_estimated and second.start_estimated)
        self.assertAlmostEqual(first.end_time, expected/30)
        self.assertEqual(first.traj_end_idx, math.ceil(expected))
        self.assertEqual(first.missing_frames + second.missing_frames, 10)
        self.assertFalse(session_laps(rows[:47], 30, GATE, world=True))
        self.assertFalse(session_laps(rows[37:], 30, GATE, world=True))
        # A hidden return outside the ends of the gate is no extra pass.
        rows = circuit()
        for i in range(15, 31):
            rows[i]['observed'] = False
        first, second = session_laps(rows, 30, GATE, world=True)
        self.assertFalse(first.estimated)
        self.assertEqual(first.missing_frames, 16)
        self.assertFalse(second.has_gaps)
        # The car was gone for 17/30 s, long enough to pass the line unseen.
        self.assertIsNone(first.lap_time)
        self.assertAlmostEqual(second.lap_time, 1.)

    def test_a_loss_over_the_limit_leaves_one_span_without_a_time_in_either_input(self):
        # A lap takes 2 s. The car crosses the line on frame 13 and every 60 frames after it.
        line = ((450., 300.), (550., 300.))
        def drive(seen, back):
            turns = [(frame, math.tau * (frame - 13) / 60) for frame in range(400) if not seen < frame < back]
            return [dict(frame=frame, x=300 + 200*math.cos(turn), y=300 + 200*math.sin(turn), observed=True)
                    for frame, turn in turns]
        for seen, back, times in ((127, 138, [2]*6),              # a crossing inside 0.37 s is estimated
                                  (126, 139, [2, None, 2, 2, 2]),
                                  (113, 153, [2, None, 2, 2, 2]),  # the straight segment misses the line
                                  (90, 103, [2, None, 2, 2, 2, 2])):  # one lap, but nobody saw all of it
            with self.subTest(seen=seen, back=back):
                rows = drive(seen, back)
                laps = session_laps(rows, 30, line, world=False)
                self.assertEqual([lap.lap_time and round(lap.lap_time, 2) for lap in laps], times)
                clock = Clock(line, LIVE)
                spans = [clock.observe(row['frame']/30, (row['x'], row['y'])) for row in rows]
                self.assertEqual([round(span.duration, 2) if span.whole else None for span in spans if span], times)

    def test_manual_reacquisition_closes_gate_gap_without_filling_telemetry(self):
        rows = circuit()
        for i in range(41, 45):
            rows[i].update(observed=False, state='lost')
        rows[45]['state'] = 'corrected'
        car, = analyse(dict(video=dict(fps=30), cars=[dict(id=1,samples=rows)]),
                       gate_calibration())['cars']
        first, second = car['laps']
        expected = 40 + 5 * (20 - rows[40]['y']) / (rows[45]['y'] - rows[40]['y'])
        self.assertAlmostEqual(first['end_time'], expected/30)
        self.assertEqual(first['end_time'], second['start_time'])
        self.assertTrue(first['end_estimated'] and second['start_estimated'])
        self.assertIsNone(car['samples'][45]['speed'])
        self.assertIsNone(car['samples'][45]['g_total'])

    def test_resume_after_missing_projection_preserves_lap_but_initialization_does_not(self):
        rows = circuit()
        rows[20]['world'] = None
        rows[21]['state'] = 'corrected'
        first, second = session_laps(rows, 30, GATE, world=True)
        self.assertTrue(first.has_gaps)
        self.assertFalse(first.estimated)
        self.assertEqual(first.missing_frames, 1)
        rows[21]['state'] = 'initialized'
        lap, = session_laps(rows, 30, GATE, world=True)
        self.assertEqual(lap.start_frame, second.start_frame)

    def test_manual_reset_discards_lap_in_progress(self):
        rows = circuit()
        rows[20]['state'] = 'corrected'
        lap, = session_laps(rows, 30, GATE, world=True)
        self.assertEqual((lap.lap_number, lap.start_frame, lap.end_frame), (1,43,73))
        rows[43].update(state='corrected', observed=False)
        self.assertFalse(session_laps(rows, 30, GATE, world=True))

    def test_interpolated_fastest_lap_preserves_missing_telemetry(self):
        rows = circuit()
        rows[73].update(state='lost', observed=False)
        car, = analyse(dict(video=dict(fps=30), cars=[dict(id=1,samples=rows)]),
                       gate_calibration())['cars']
        self.assertEqual(fastest(car)['lap_number'], 2)
        self.assertTrue(fastest(car)['estimated'])
        self.assertAlmostEqual(car['summary']['best'], 1.)
        self.assertIsNone(car['samples'][73]['world'])
        self.assertIsNone(car['samples'][73]['speed'])
        self.assertIsNone(car['samples'][73]['g_total'])

    def test_touches_reverse_passes_and_chatter_do_not_count(self):
        clock = Clock(GATE, Policy(minimum=1, gap=1, lost=99, lock=False))
        touch = [(25,17), (25,20), (25,17), (25,20), (26,20), (25,21)]
        for i, point in enumerate(touch):
            clock.observe(i, point)
            self.assertIsNone(clock.start)
        wobble = [dict(frame=i, x=25, y=20.01 if (i//10) % 2 else 19.99, observed=True)
                  for i in range(80)]
        self.assertFalse(session_laps(wobble, 30, GATE, world=False))
        self.assertFalse(session_laps(circuit(), 120, GATE, world=False))

    def test_fastest_lap_stats_are_per_car_and_exclude_partial_laps(self):
        raw = dict(video=dict(fps=30), cars=[dict(id=1,samples=circuit()),
                                              dict(id=2,samples=circuit()[:25])])
        raw['cars'][0]['samples'][50]['observed'] = False
        first, other = analyse(raw, gate_calibration())['cars']
        self.assertEqual(fastest(first)['lap_number'], 2)
        self.assertFalse(fastest(first)['estimated'])
        self.assertAlmostEqual(first['summary']['best'], 1.)
        self.assertTrue(first['laps'][1]['has_gaps'])
        self.assertIsNone(first['samples'][50]['speed'])
        self.assertIsNone(first['samples'][51]['speed'])
        self.assertEqual((other['summary']['laps'], other['summary']['best']), (0, None))
        self.assertFalse(analyse(raw, None)['cars'][0]['laps'])

    def test_csv_assigns_shared_crossing_to_next_lap_and_omits_partial_laps(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            user = root/'users'/'driver'
            (user/'videos').mkdir(parents=True)
            (user/'videos'/'test.mp4').touch()
            with RunClient(create_api(root, serve_frontend=False), root) as client:
                act_as(client.app, 'driver')
                with patch('src.web.services.media.video_metadata', return_value={'frames': 85}):
                    video_id = client.import_run()
                samples = circuit()
                samples[20]['observed'] = False
                samples[73].update(observed=False, state='lost')
                raw = dict(video=dict(id=video_id, fps=30), start_frame=0, end_frame=84,
                           cars=[dict(id=1,samples=samples)])
                save_setup(client.store, 'driver', video_id, calibration=gate_calibration())
                publish_tracks(client.store, 'driver', video_id, raw)
                with patch('src.web.services.result_service.TrackPlane', side_effect=ValueError('test image space')):
                    table = client.get(f'/api/videos/{video_id}/export/csv')
                self.assertEqual(table.status_code, 200)
                rows = list(csv.DictReader(io.StringIO(table.text)))
                self.assertEqual([rows[i]['lap_number'] for i in (2,3,42,43,72,73)], ['', '1','1','2','2',''])
                self.assertEqual(rows[3]['lap_has_gaps'], '1')
                self.assertEqual(rows[3]['lap_estimated'], '0')
                self.assertEqual(rows[43]['lap_estimated'], '1')
                self.assertEqual(rows[43]['lap_has_gaps'], '1')
                self.assertAlmostEqual(float(rows[43]['lap_time_s']), 1.)


def stadium(d, straight=240., radius=40.):
    """An oval with two straights. d is the distance from the start of the top straight."""
    length = 2 * straight + 2 * math.pi * radius
    d %= length
    if d < straight:
        return 60 + d, 50.
    d -= straight
    if d < math.pi * radius:
        return 300 + radius * math.sin(d / radius), 90 - radius * math.cos(d / radius)
    d -= math.pi * radius
    if d < straight:
        return 300 - d, 130.
    a = (d - straight) / radius
    return 60 - radius * math.sin(a), 90 + radius * math.cos(a)


def one_straight(d, lane=100., weave=30.):
    """A 300 px straight along y=300 driven in +x, and a weaving return one lane above it."""
    straight, radius = 300., lane / 2
    d %= 2 * straight + math.tau * radius
    if d < straight:
        return 50 + d, 300.
    d -= straight
    if d < math.pi * radius:
        return 350 + radius * math.sin(d / radius), 300 - radius + radius * math.cos(d / radius)
    d -= math.pi * radius
    if d < straight:
        return 350 - d, 300 - lane + weave * math.sin(math.tau * 3 * d / straight)
    a = (d - straight) / radius
    return 50 - radius * math.sin(a), 300 - radius - radius * math.cos(a)


def driven(shape, length, periods, lead=0.):
    """One row per frame. Each lap slows in the same places, so a lap from any line lasts its period."""
    rows, start = [], 0
    for period in periods:
        for frame in range(period):
            u = frame / period
            x, y = shape((u - .04 * math.sin(math.tau * 2 * u) + lead) * length)
            rows.append(dict(frame=start + frame, observed=True, state='tracked', x=x, y=y,
                             bbox=[x - 5, y - 5, 10, 10]))
        start += period
    return rows


class DefaultFinishTests(unittest.TestCase):
    def choose(self, rows, fps=20):
        path = [(row['frame'], (row['x'], row['y'])) for row in rows if row['observed']]
        return default_finish(path, 10, gap=.25 * fps)

    def test_oval_gets_a_line_across_the_entry_of_a_straight_and_keeps_its_lap_times(self):
        periods = (160, 160, 160, 160)
        rows = driven(stadium, 480 + 80 * math.pi, periods, lead=.3)
        chosen = self.choose(rows)
        (ax, ay), (bx, by) = chosen['line']
        # The diagonal D of the path is 331 px. The entry lies 0.1 D into a straight, at a right angle to it.
        self.assertAlmostEqual(ax, bx, delta=.5)
        self.assertIn(round((ay + by) / 2), (50, 130))
        entry = ax - 60 if (ay + by) / 2 < 90 else 300 - ax
        self.assertTrue(20 < entry < 80, entry)
        # 1.5 car sizes beyond the single driven line on each side, and far from the other straight.
        self.assertAlmostEqual(abs(ay - by), 30, delta=.5)
        laps = session_laps(rows, 20, chosen['line'], world=False)
        self.assertEqual(len(laps), len(periods) - 1)
        for lap in laps:
            self.assertAlmostEqual(lap.lap_time * 20, 160, delta=.1)
            self.assertFalse(lap.estimated)

    def test_the_one_long_straight_wins_and_a_neighbouring_lane_cannot_cross_the_line(self):
        rows = driven(one_straight, 600 + 100 * math.pi, (200, 200, 200))
        chosen = self.choose(rows)
        (ax, ay), (bx, by) = chosen['line']
        self.assertAlmostEqual(ax, bx, delta=.5)
        self.assertTrue(50 < ax < 150, ax)
        # 1.5 car sizes beyond the driven line on each side. The return lane is 70 px away.
        self.assertEqual([round(ay), round(by)], [285, 315])
        laps = session_laps(rows, 20, chosen['line'], world=False)
        self.assertEqual([round(lap.lap_time * 20, 1) for lap in laps], [200., 200.])
        # Passes one car apart are the same straight, and the line covers all of them.
        wide = [dict(row, y=row['y'] + 8 * (row['frame'] // 200)) for row in rows]
        (_, ay), (_, by) = self.choose(wide)['line']
        self.assertEqual([round(ay), round(by)], [285, 331])
        # A return lane that weaves 16 to 28 px away stops the line halfway to its nearest pass.
        near = lambda d: one_straight(d, lane=22., weave=6.)
        rows = driven(near, 600 + 22 * math.pi, (200, 200, 200))
        (_, ay), (_, by) = line = self.choose(rows)['line']
        self.assertEqual(round(by), 315)
        self.assertTrue(286 <= ay <= 292, ay)
        self.assertEqual([round(lap.lap_time * 20, 1) for lap in session_laps(rows, 20, line, world=False)],
                         [200., 200.])

    def test_no_line_without_a_sustained_path(self):
        rows = driven(stadium, 480 + 80 * math.pi, (160,))
        self.assertIsNone(self.choose(rows[:12]))
        # A parked car jitters inside its own size.
        parked = [dict(row, x=100 + (row['frame'] % 3), y=80.) for row in rows]
        self.assertIsNone(self.choose(parked))
        self.assertIsNone(default_finish([], 10, gap=5))
        # Positions a second apart are separate runs, each too short to judge.
        self.assertIsNone(self.choose([dict(row, frame=row['frame'] * 20) for row in rows[:60]]))

    def test_recording_without_a_line_is_timed_from_the_default_and_says_so(self):
        rows = driven(stadium, 480 + 80 * math.pi, (160, 160, 160), lead=.3)
        raw = dict(video=dict(fps=20), cars=[dict(id=1, samples=rows), dict(id=2, samples=rows[:330])])
        result = analyse(raw, None)
        finish = result['finish']
        self.assertEqual((finish['placed'], finish['default'], finish['world']), (True, True, None))
        self.assertEqual(finish['line'], self.choose(rows)['line'])
        self.assertTrue(0 <= finish['frame'] < len(rows))
        self.assertEqual([len(car['laps']) for car in result['cars']], [2, 1])
        self.assertEqual(result['cars'][0]['summary']['laps'], 2)
        # A line from the driver always replaces it.
        drawn = analyse(raw, None, timing=TimingLine(finish=[(200, 30), (200, 70)]))
        self.assertEqual(drawn['finish'], dict(placed=True, default=False, line=[(200, 30), (200, 70)],
                                              frame=0, world=None))
        self.assertEqual(len(drawn['cars'][0]['laps']), 2)
