"""The three downloads in a Run must describe the displayed revision."""
import csv
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from browser_fixture import measured_run, seed
from src.web.api import create_api
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.recording_store import RecordingStore


class ReportExportTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        measured_run(root, *seed(root))
        store = RecordingStore(root, require_run=True)
        (session, _), = ActivityWorkspace(store, 'local').catalogue.activities()
        run, = session.runs
        link, = run.sources
        self.url = '/api/videos/' + link.id
        self.saved = f'/api/activities/{session.id}/runs/{run.id}/sources/{link.id}/report'
        with patch.dict(os.environ, RC_STUDIO_DATA=str(root)):
            app = create_api(desktop=True, serve_frontend=False)
        self.client = self.enterContext(TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)))
        owner = {'X-RC-Session': session.id, 'X-RC-Run': run.id, 'X-RC-Source': link.id}
        report = self.client.get(self.url + '/results', headers=owner).raise_for_status()
        self.headers = {**owner, **{key: report.headers[key] for key in ('X-RC-Setup', 'X-RC-Tracks')}}
        self.screen = report.json()

    def test_offline_report_returns_and_validates_the_same_versions_on_each_read(self):
        pins = {name: self.headers[name] for name in ('X-RC-Setup', 'X-RC-Tracks')}
        for headers in ({}, pins):
            reply = self.client.get(self.saved, headers=headers).raise_for_status()
            for name, version in pins.items():
                self.assertEqual(reply.headers[name], version)
        for name in pins:
            reply = self.client.get(self.saved, headers={**pins, name: 'stale'})
            self.assertEqual(reply.status_code, 409)
            self.assertEqual(reply.headers['X-RC-Conflict'], name.split('-')[-1].lower())

    def test_downloads_use_the_displayed_measurement_and_owner(self):
        with patch('src.web.services.result_service.analyse', side_effect=AssertionError('measured twice')):
            for fmt in ('json', 'csv'):
                reply = self.client.get(self.url + '/export/' + fmt, headers=self.headers).raise_for_status()
                for key, value in self.headers.items():
                    self.assertEqual(reply.headers.get(key), value)
                if fmt == 'json':
                    self.assertEqual(reply.json(), self.screen)
                else:
                    rows = list(csv.DictReader(io.StringIO(reply.text)))
                    self.assertEqual(len(rows), len(self.screen['cars'][0]['samples']))
                    self.assertEqual(rows[0]['car_name'], self.screen['cars'][0]['name'])

    def test_peer_changes_cannot_silently_replace_the_displayed_report(self):
        self.client.patch(self.url + '/cars/7', headers=self.headers, json={'name': 'New'}).raise_for_status()
        self.assert_conflict('tracks')

    def test_peer_calibration_change_invalidates_downloads(self):
        inputs = self.client.get(self.url, headers=self.headers).raise_for_status().json()
        body = dict(inputs['calibration'], finish=[])
        self.client.put(self.url + '/calibration', headers=self.headers, json=body).raise_for_status()
        self.assert_conflict('setup')

    def assert_conflict(self, kind):
        for fmt in ('json', 'csv'):
            with self.subTest(kind=kind, fmt=fmt):
                reply = self.client.get(self.url + '/export/' + fmt, headers=self.headers)
                self.assertEqual(reply.status_code, 409)
                self.assertEqual(reply.headers.get('X-RC-Conflict'), kind)
                self.assertNotIn('content-disposition', reply.headers)

    def test_a_partial_or_foreign_editor_cannot_export(self):
        for key in self.headers:
            with self.subTest(key=key):
                headers = self.headers.copy()
                headers.pop(key)
                reply = self.client.get(self.url + '/export/json', headers=headers)
                self.assertIn(reply.status_code, (404, 409))
        foreign = {**self.headers, 'X-RC-Run': 'other'}
        self.assertEqual(self.client.get(self.url + '/export/csv', headers=foreign).status_code, 404)
