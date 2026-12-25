"""Characterize the public result and export formats without a tracker."""

import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from run_fixture import publish_tracks, save_setup, stub_link

from fastapi.testclient import TestClient

from src.analysis.trajectory_csv import laps_at_frames, trajectory_csv
from src.web.api import create_api
from src.web.services.recording_store import RecordingStore


def measured(video_id):
    def row(frame, state, observed, **extra):
        return dict(frame=frame, state=state, observed=observed, x=2, y=3, world=None,
                    speed=None, phase=None, accel=None, g_long=None, g_lat=None,
                    g_total=None, turn_rate_dps=None, **extra)

    return dict(
        video=dict(id=video_id, fps=20),
        extension={'unknown': [None, 0, 3.141592653589793]},
        cars=[dict(id=8, name='=A,1', samples=[
            row(19, 'lost', False, recovery=dict(x=1, y=4, score=.8)),
            row(20, 'tracked', True, reidentified=True),
            row(30, 'predicted', False),
            row(40, 'tracked', True),
        ], laps=[
            dict(lap_number=1, start_frame=20, end_frame=30, start_time=1., end_time=1.5123456789,
                 lap_time=.5123456789, estimated=True, has_gaps=True),
            dict(lap_number=2, start_frame=30, end_frame=40, start_time=1.5123456789, end_time=2.0123456789,
                 lap_time=.5, estimated=False, has_gaps=False),
        ])],
    )


class ContractTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        with patch.dict(os.environ, RC_STUDIO_DATA=temp.name):
            app = create_api(desktop=True, serve_frontend=False)
        self.client = self.enterContext(TestClient(app, client=('127.0.0.1', 50000),
                                                  base_url='http://127.0.0.1'))
        store = RecordingStore(root)
        self.video = store.videos_dir('local') / 'test.mp4'
        self.video.touch()
        self.key = stub_link(store, 'local')
        self.url = '/api/videos/' + self.key
        tracks = dict(measured(self.key), start_frame=19, end_frame=40)
        publish_tracks(store, 'local', self.key, tracks)

    def test_public_bytes_and_csv_crossings(self):
        result = measured(self.key)
        with patch('src.web.services.result_service.analyse', return_value=result):
            response = self.client.get(self.url + '/results')
            self.assertEqual(response.content, json.dumps(result, separators=(',', ':')).encode())
            exported = self.client.get(self.url + '/export/json')
            self.assertEqual(exported.content, json.dumps(result).encode())
            csv = self.client.get(self.url + '/export/csv')
        self.assertEqual(csv.headers['content-disposition'], 'attachment; filename="trajectory.csv"')
        self.assertEqual(csv.content, (
            'car_id,frame,time_s,x_px,y_px,state,observed,x_m,y_m,speed_kmh,rf_x_px,rf_y_px,rf_score,'
            'rf_x_m,rf_y_m,accel_m_s2,phase,g_long,g_lat,g_total,turn_rate_dps,lap_number,lap_time_s,'
            'lap_has_gaps,lap_estimated,car_name,reidentified\r\n'
            '8,19,0.95,,,lost,0,,,,1,4,0.8,,,,,,,,,,,,,"\'=A,1",0\r\n'
            '8,20,1.0,2,3,tracked,1,,,,,,,,,,,,,,,1,0.5123456789,1,1,"\'=A,1",1\r\n'
            '8,30,1.5,2,3,predicted,0,,,,,,,,,,,,,,,2,0.5,0,0,"\'=A,1",0\r\n'
            '8,40,2.0,2,3,tracked,1,,,,,,,,,,,,,,,,,,,"\'=A,1",0\r\n'
        ).encode())

    def test_two_cars_share_name_and_lap_number_but_keep_separate_times(self):
        result = measured(self.key)
        second = measured(self.key)['cars'][0]
        second['id'] = 2
        second['laps'][0]['lap_time'] = .75
        result['cars'].append(second)
        rows = list(csv.DictReader(io.StringIO(trajectory_csv(result))))
        crossing = [(r['car_id'], r['lap_number'], r['lap_time_s']) for r in rows if r['frame'] == '20']
        self.assertEqual(crossing, [('8', '1', '0.5123456789'), ('2', '1', '0.75')])

    def test_frame_ownership_at_shared_crossings_and_after_skipped_frames(self):
        laps = [dict(lap_number=i, lap_time=1.0, start_frame=i * 10, end_frame=i * 10 + 10) for i in range(1, 5)]
        self.assertEqual(list(laps_at_frames(laps, [7, 10, 19, 20, 41, 50])),
                         [None, laps[0], laps[0], laps[1], laps[3], None])
        untimed = [dict(lap_number=1, lap_time=9.000004)]
        self.assertEqual(list(laps_at_frames(untimed, [0, 1])), [None, None])

    def test_old_archives_are_neither_exposed_nor_overwritten(self):
        archives = self.video.parent.parent / 'sessions'
        archives.mkdir()
        key = 'a' * 24
        original = archives / (key + '.zip')
        original.write_bytes(b'original')
        url = '/api/sessions/' + key
        for path in ('/api/sessions', url, url + '/bird.jpg'):
            self.assertEqual(self.client.get(path).status_code, 404)
        self.assertEqual(self.client.post(self.url + '/sessions', json={'name': 'Old'}).status_code, 404)
        self.assertEqual(list(archives.iterdir()), [original])
        self.assertEqual(original.read_bytes(), b'original')
