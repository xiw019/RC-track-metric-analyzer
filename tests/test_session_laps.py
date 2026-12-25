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
from run_fixture import RunClient, publish_tracks, save_setup

from src.auth import UserManager
from src.core.lap_detector import LapDetector
from src.web.api import create_api
from src.web.measurements import analyse, matrix_for
from src.web.schemas import Calibration


GATE = ((20., 20.), (30., 20.))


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
        self.assertAlmostEqual(car['stats']['measured_distance'], 10.)
        self.assertAlmostEqual(car['samples'][1]['speed'], 28.8)  # 4 metres in half a second.
        with self.assertRaisesRegex(ValueError, 'four distinct corners'):
            matrix_for(Calibration(points=[(0,0), (1,1), (2,2), (3,3)], width=4, height=2))
        with patch.object(cv2, 'getPerspectiveTransform', return_value=np.zeros((3, 3))):
            with self.assertRaisesRegex(ValueError, 'singular'):
                matrix_for(cal)

    def test_overhead_line_updates_both_cars_without_retracking_or_realigning(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            UserManager(str(root/'users.json')).register('driver', 'test-password-123')
            user = root/'users'/'driver'
            (user/'videos').mkdir(parents=True)
            video = user/'videos'/'test.avi'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 30, (100, 80))
            for _ in range(85):
                writer.write(np.full((80,100,3), 80, np.uint8))
            writer.release()
            with RunClient(create_api(root, serve_frontend=False), root) as client:
                client.post('/api/login', json=dict(username='driver', password='test-password-123'))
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
                    self.assertEqual([c['stats']['best_lap_number'] for c in result['cars']], [2,1])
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
            UserManager(str(root/'users.json')).register('driver', 'test-password-123')
            user = root/'users'/'driver'
            (user/'videos').mkdir(parents=True)
            (user/'videos'/'test.mp4').touch()
            meta = dict(width=100, height=80, fps=30, frames=85)
            with RunClient(create_api(root, serve_frontend=False), root) as client, patch('src.web.services.media.video_metadata', return_value=meta):
                client.post('/api/login', json=dict(username='driver', password='test-password-123'))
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
                self.assertEqual([c['stats']['best_lap_number'] for c in result['cars']], [2, 1])
                self.assertIsNone(result['cars'][0]['stats']['measured_distance'])
                self.assertTrue(all(s['speed'] is None for c in result['cars'] for s in c['samples']))
                self.assertEqual(client.put(url+'/timing', json={'finish': []}).status_code, 200)
                self.assertFalse(client.get(url+'/results').json()['cars'][0]['laps'])
                self.assertEqual(json.loads(tracks.read_text()), raw)
                save_setup(client.store, 'driver', video_id, calibration=gate_calibration())
                self.assertEqual(client.put(url+'/timing', json=gate).status_code, 409)

    def test_subframe_timestamps_and_video_frame_indices(self):
        points = [(10,25,17),(11,25,21),(12,31,22),(13,31,19),(14,25,19),(15,25,24)]
        detector = LapDetector(*GATE)
        observations = ((i, frame, (x, y), False) for i, (frame, x, y) in enumerate(points))
        lap, = detector._time(observations, fps=10, min_frames=1)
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
        detector = LapDetector(*reversed(GATE))
        self.assertFalse(detector.detect_session_laps(rows, 30, world=False))
        rows[20].update(observed=False, state='predicted')
        del rows[21]
        first, second = detector.detect_session_laps(rows, 30, world=True)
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
                first, second = LapDetector(*GATE).detect_session_laps(rows, 30, world=True)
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
        detector = LapDetector(*GATE)
        first, second = detector.detect_session_laps(rows, 30, world=True)
        expected = 36 + 11 * (20 - rows[36]['y']) / (rows[47]['y'] - rows[36]['y'])
        self.assertTrue(first.end_estimated and second.start_estimated)
        self.assertAlmostEqual(first.end_time, expected/30)
        self.assertEqual(first.traj_end_idx, math.ceil(expected))
        self.assertEqual(first.missing_frames + second.missing_frames, 10)
        self.assertFalse(detector.detect_session_laps(rows[:47], 30, world=True))
        self.assertFalse(detector.detect_session_laps(rows[37:], 30, world=True))
        # A hidden return outside the ends of the gate is no extra pass.
        rows = circuit()
        for i in range(15, 31):
            rows[i]['observed'] = False
        first, second = detector.detect_session_laps(rows, 30, world=True)
        self.assertFalse(first.estimated)
        self.assertEqual(first.missing_frames, 16)
        self.assertFalse(second.has_gaps)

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
        detector = LapDetector(*GATE)
        first, second = detector.detect_session_laps(rows, 30, world=True)
        self.assertTrue(first.has_gaps)
        self.assertFalse(first.estimated)
        self.assertEqual(first.missing_frames, 1)
        rows[21]['state'] = 'initialized'
        lap, = detector.detect_session_laps(rows, 30, world=True)
        self.assertEqual(lap.start_frame, second.start_frame)

    def test_manual_reset_discards_lap_in_progress(self):
        rows = circuit()
        rows[20]['state'] = 'corrected'
        lap, = LapDetector(*GATE).detect_session_laps(rows, 30, world=True)
        self.assertEqual((lap.lap_number, lap.start_frame, lap.end_frame), (1,43,73))
        rows[43].update(state='corrected', observed=False)
        self.assertFalse(LapDetector(*GATE).detect_session_laps(rows, 30, world=True))

    def test_interpolated_fastest_lap_preserves_missing_telemetry(self):
        rows = circuit()
        rows[73].update(state='lost', observed=False)
        car, = analyse(dict(video=dict(fps=30), cars=[dict(id=1,samples=rows)]),
                       gate_calibration())['cars']
        self.assertEqual(car['stats']['best_lap_number'], 2)
        self.assertTrue(car['stats']['best_lap_estimated'])
        self.assertAlmostEqual(car['stats']['best_lap_time'], 1.)
        self.assertIsNone(car['samples'][73]['world'])
        self.assertIsNone(car['samples'][73]['speed'])
        self.assertIsNone(car['samples'][73]['g_total'])

    def test_touches_reverse_passes_and_chatter_do_not_count(self):
        detector = LapDetector(*GATE)
        touch = [(25,17), (25,20), (25,17), (25,20), (26,20), (25,21)]
        events = detector._events((i, i, point, False) for i, point in enumerate(touch))
        self.assertFalse(any(event is not None for event in events))
        wobble = [dict(frame=i, x=25, y=20.01 if (i//10) % 2 else 19.99, observed=True)
                  for i in range(80)]
        self.assertFalse(detector.detect_session_laps(wobble, 30, world=False))
        self.assertFalse(detector.detect_session_laps(circuit(), 120, world=False))

    def test_fastest_lap_stats_are_per_car_and_exclude_partial_laps(self):
        raw = dict(video=dict(fps=30), cars=[dict(id=1,samples=circuit()),
                                              dict(id=2,samples=circuit()[:25])])
        raw['cars'][0]['samples'][50]['observed'] = False
        first, other = analyse(raw, gate_calibration())['cars']
        self.assertEqual(first['stats']['best_lap_number'], 2)
        self.assertFalse(first['stats']['best_lap_estimated'])
        self.assertAlmostEqual(first['stats']['best_lap_time'], 1.)
        self.assertTrue(first['laps'][1]['has_gaps'])
        self.assertIsNone(first['samples'][50]['speed'])
        self.assertIsNone(first['samples'][51]['speed'])
        self.assertIsNone(other['stats']['best_lap_time'])
        self.assertIsNone(other['stats']['best_lap_number'])
        self.assertFalse(analyse(raw, None)['cars'][0]['laps'])

    def test_csv_assigns_shared_crossing_to_next_lap_and_omits_partial_laps(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            UserManager(str(root/'users.json')).register('driver', 'test-password-123')
            user = root/'users'/'driver'
            (user/'videos').mkdir(parents=True)
            (user/'videos'/'test.mp4').touch()
            with RunClient(create_api(root, serve_frontend=False), root) as client:
                client.post('/api/login', json=dict(username='driver',password='test-password-123'))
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
