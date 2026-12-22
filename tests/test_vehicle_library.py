"""Desktop identity library, transactions and capture policy."""
from datetime import date
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import numpy as np

from src.domain.activity import ActivitySession
from src.live.continuous import Continuous
from src.web.api import create_api
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore


class VehicleLibraryTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        with patch.dict('os.environ', {'RC_STUDIO_DATA': root}):
            app = create_api(desktop=True, serve_frontend=False)
        self.client = self.enterContext(TestClient(app, base_url='http://127.0.0.1',
                                                   client=('127.0.0.1', 5000)))
        self.workspace = ActivityWorkspace(RecordingStore(Path(root)), 'local')
        self.store = self.session('a')
        self.url = '/api/practice/' + self.store.session + '/identities'

    def session(self, letter):
        key = letter * 24
        self.workspace.catalogue.save(ActivitySession(key, 'Practice', date.today()))
        store = PracticeStore(self.workspace, key)
        store.prepare()
        return store

    def add(self, start, run=None, store=None):
        store = store or self.store
        run, key, number = store.admit(run, start, {})
        store.sample(key, start, (100, 120, 20, 15))
        store.sample(key, start+3, (130, 120, 20, 15))
        store.flush(lap=(key, 1, start+3, 3), leaving=[key], reason='absent')
        return run, key, number

    @staticmethod
    def change(row, target):
        return dict(stint=row['id'], previous=row['vehicle'], target=target,
                    revision=len(row['corrections']))

    def test_batch_moves_every_lap_and_undo_can_restore_empty_entries(self):
        run, _, _ = self.add(0)
        self.add(5, run)
        self.add(10, run)
        before = self.store.history()
        target = before[0]['vehicle_id']
        self.assertEqual(self.client.post(self.url, json=dict(vehicle=target, name='Lime')).status_code, 200)
        moves = [self.change(row, target) for row in before[1:]]
        result = self.client.patch(self.url, json=dict(changes=moves)).json()
        self.assertEqual(len(result['identities']), 1)
        after = result['entries']
        self.assertEqual([e['vehicle_id'] for e in after], [target]*3)
        self.assertEqual([e['laps'] for e in after], [e['laps'] for e in before])
        report = self.client.get(self.url.replace('identities', 'runs/'+run)).json()
        self.assertEqual([e['name'] for e in report['entries']], ['Lime']*3)
        self.assertEqual(len(report['laps']), 3)
        undo = [self.change(a, b['vehicle_id']) for a, b in zip(after[1:], before[1:])]
        self.assertEqual(self.client.patch(self.url, json=dict(changes=undo)).status_code, 200)
        self.assertEqual([e['vehicle_id'] for e in self.store.history()], [e['vehicle_id'] for e in before])
        self.assertEqual(self.client.patch(self.url, json=dict(changes=moves)).status_code, 409)

    def test_partial_conflict_and_active_stint_roll_back_whole_batch(self):
        run, _, _ = self.add(0)
        self.add(5, run)
        self.add(1, run)
        self.store.admit(run, 12, {})
        before = self.store.history()
        for bad in before[2:]:
            changes = [self.change(row, before[0]['vehicle_id']) for row in [before[1], bad]]
            self.assertEqual(self.client.patch(self.url, json=dict(changes=changes)).status_code, 409)
            self.assertEqual(self.store.history(), before)

    def test_only_named_identities_can_be_selected_across_sessions(self):
        self.add(0)
        other = self.session('b')
        self.add(0, store=other)
        row = other.history()[0]
        path = '/api/practice/' + other.session + '/identities'
        private = self.store.history()[0]['vehicle_id']
        invalid = dict(changes=[self.change(row, private)])
        self.assertEqual(self.client.patch(path, json=invalid).status_code, 404)
        data = self.client.post(self.url, json=dict(name='Silver')).json()
        target = next(c['id'] for c in data['identities'] if c['name']=='Silver')
        self.assertNotEqual(row['vehicle_id'], target)
        payload = dict(changes=[self.change(row, target)])
        self.assertEqual(self.client.patch(path, json=payload).status_code, 200)
        self.assertEqual(other.history()[0]['vehicle_id'], target)
        self.assertEqual(self.store.history()[0]['vehicle_id'], private)

    def test_crop_is_scoped_and_data_only_never_saves_images(self):
        other = self.session('b')
        for policy in ('data', 'photos'):
            live = Continuous(self.store, policy)
            live.arm([(0,0),(1279,0),(1279,719),(0,719)], [(600,0),(600,719)])
            for i in range(50):
                frame = np.full((720,1280,3), 45, np.uint8)
                if i >= 10:
                    x = 120 + 5*i
                    frame[80:95, x:x+24] = (100, 220, 140)
                live.frame(i/30, frame, b'')
            live.disconnect('stopped')
            row = self.store.history()[-1]
            url = self.url.replace('identities', 'photos/'+row['id'])
            response = self.client.get(url)
            self.assertEqual(self.client.get(url.replace(self.store.session, other.session)).status_code, 404)
            if policy == 'data':
                self.assertEqual(response.status_code, 204)
            else:
                self.assertEqual(response.status_code, 200)
                image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(image.shape[:2], (21, 30))

    def test_legacy_saved_clip_uses_stint_clock_and_handles_missing_video(self):
        run, stint, _ = self.add(1)
        path = self.store.reserve(run, 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        self.store.clip_state(path.name, 'saved')
        url = self.url.replace('identities', 'photos/' + stint)
        with patch('src.web.services.vehicle_library.cv2.VideoCapture') as capture:
            reader = capture.return_value
            reader.read.return_value = True, np.full((720, 1280, 3), 90, np.uint8)
            response = self.client.get(url)
            self.assertEqual(response.status_code, 200)
            reader.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 30)
            reader.release.assert_called_once()
        path.unlink()
        self.assertEqual(self.client.get(url).status_code, 204)
