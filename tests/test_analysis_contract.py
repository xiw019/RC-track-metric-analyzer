"""Characterize the public result, archive and export formats without a tracker."""

import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient

from src.analysis.recorded import RecordedAnalysis
from src.analysis.trajectory_csv import trajectory_csv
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
            dict(lap_number=1, start_frame=20, end_frame=30, lap_time=.5123456789,
                 estimated=True, has_gaps=True),
            dict(lap_number=2, start_frame=30, end_frame=40, lap_time=.5,
                 estimated=False, has_gaps=False),
        ])],
    )


class ContractTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        with patch.dict(os.environ, RC_STUDIO_DATA=temp.name):
            app = create_api(desktop=True, serve_frontend=False, legacy_api=True)
        self.client = self.enterContext(TestClient(app, client=('127.0.0.1', 50000),
                                                  base_url='http://127.0.0.1'))
        store = RecordingStore(root)
        self.video = store.videos_dir('local') / 'test.mp4'
        self.video.touch()
        self.key, = store.listing('local')
        self.url = '/api/videos/' + self.key
        store.atomic_json(store.artifact('local', self.key, 'tracks.json'), {})
        self.archives = self.video.parent.parent / 'sessions'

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
        analysis = RecordedAnalysis(result)
        with patch('src.analysis.recorded.Telemetry', side_effect=AssertionError):
            rows = list(csv.DictReader(io.StringIO(trajectory_csv(analysis))))
        crossing = [(r['car_id'], r['lap_number'], r['lap_time_s']) for r in rows if r['frame'] == '20']
        self.assertEqual(crossing, [('8', '1', '0.5123456789'), ('2', '1', '0.75')])

    def test_legacy_result_uses_route_identity_without_adding_json_fields(self):
        result = measured(self.key)
        del result['video']['id']
        del result['cars'][0]['id']
        original = json.dumps(result)
        with patch('src.web.services.result_service.analyse', return_value=result):
            saved = self.client.post(self.url + '/sessions', json={'name': 'Old'})
            self.assertEqual(saved.status_code, 201)
            self.assertEqual(saved.json()['laps'], 2)
            self.assertEqual(self.client.get(self.url + '/export/json').content, original.encode())
        key = saved.json()['id']
        self.video.unlink()
        stored = self.client.get('/api/sessions/' + key).json()
        self.assertEqual(stored['result'], result)
        report = RecordedAnalysis(stored['result'], report_id=stored['metadata']['id']).report
        self.assertEqual((report.id, report.recording_id), (key, None))

    def test_existing_archive_opens_without_video_or_measurement(self):
        self.video.unlink()
        self.archives.mkdir()
        key = 'a' * 24
        meta = dict(id=key, video_id=self.key, version=1, name='A', created=123,
                    source=[12, 3], recording='test.mp4', cars=1, laps=2)
        result = measured(self.key)
        result['bird'] = dict(image=f'/api/sessions/{key}/bird.jpg')
        path = self.archives / (key + '.zip')
        with ZipFile(path, 'w') as archive:
            archive.writestr('metadata.json', json.dumps(meta))
            archive.writestr('results.json', json.dumps(result))
            archive.writestr('bird.jpg', b'original image')
        before = path.read_bytes()
        with patch('src.web.services.result_service.analyse', side_effect=AssertionError):
            url = '/api/sessions/' + key
            stored = self.client.get(url).json()
            self.assertEqual(stored, dict(metadata=meta, available=False, result=result))
            analysis = RecordedAnalysis(stored['result'], report_id=stored['metadata']['id'])
            self.assertEqual((analysis.report.id, analysis.report.recording_id), (key, self.key))
            self.assertIs(analysis.report, analysis.report)
            self.assertEqual(self.client.get(url + '/bird.jpg').content, b'original image')
            self.video.write_bytes(b'replacement')
            self.assertFalse(self.client.get(url).json()['available'])
        self.assertEqual(path.read_bytes(), before)

    def test_two_snapshots_keep_independent_images_and_leave_live_result_intact(self):
        result = measured(self.key)
        image = 'b' * 24 + '.jpg'
        live_url = f'{self.url}/bird/{image}'
        folder = self.video.parent.parent / 'studio' / self.key
        (folder / ('bird-' + image)).write_bytes(b'overhead')
        result['bird'] = dict(image=live_url, extra=42)
        with patch('src.web.services.result_service.analyse', return_value=result):
            keys = []
            for name in ('First', 'Second'):
                saved = self.client.post(self.url + '/sessions', json={'name': name})
                self.assertEqual(saved.status_code, 201)
                keys.append(saved.json()['id'])
                self.assertEqual(result['bird']['image'], live_url)
            self.assertNotEqual(*keys)
            for key in keys:
                url = '/api/sessions/' + key
                snapshot = self.client.get(url).json()
                self.assertTrue(snapshot['available'])
                report = RecordedAnalysis(snapshot['result'], report_id=snapshot['metadata']['id']).report
                self.assertEqual((report.id, report.recording_id), (key, self.key))
                self.assertEqual(snapshot['result']['bird'], dict(image=url + '/bird.jpg', extra=42))
                self.assertEqual(self.client.get(url + '/bird.jpg').content, b'overhead')

    def test_new_archive_keeps_version_members_and_unknown_fields(self):
        result = measured(self.key)
        with patch('src.web.services.result_service.analyse', return_value=result):
            response = self.client.post(self.url + '/sessions', json={'name': 'Snapshot'})
        self.assertEqual(response.status_code, 201)
        meta = response.json()
        self.assertEqual((meta['version'], meta['cars'], meta['laps']), (1, 1, 2))
        with ZipFile(self.archives / (meta['id'] + '.zip')) as archive:
            self.assertEqual(archive.namelist(), ['metadata.json', 'results.json'])
            self.assertEqual(json.loads(archive.read('metadata.json')), meta)
            self.assertEqual(archive.read('results.json'), json.dumps(result, separators=(',', ':')).encode())
