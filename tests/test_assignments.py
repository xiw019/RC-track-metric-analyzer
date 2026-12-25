"""One scenario for both inputs: the same log, undo rule and conflict checks."""

from datetime import date
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from browser_fixture import seed
from run_fixture import publish_tracks
from src.web.api import create_api
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore
import timed_run


class SharedAssignments(unittest.TestCase):
    """The first two cars never overlap. The third drives at the same time as the second."""

    spans = [(0, 10), (20, 30), (25, 40)]

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.asset, self.car, self.video = seed(root)
        self.store = RecordingStore(root)
        self.workspace = ActivityWorkspace(self.store, 'local')
        with patch.dict('os.environ', RC_STUDIO_DATA=str(root)):
            app = create_api(serve_frontend=False)
        self.client = self.enterContext(TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)))
        session, _ = self.workspace.import_session('Practice', date(2026, 12, 22), self.asset)
        self.session = session.id
        self.link = session.runs[0].sources[0].id

    def live(self):
        journal = PracticeStore(self.workspace, self.session)
        journal.prepare()
        run = None
        for start, end in self.spans:
            run, stint, _ = timed_run.admit(journal, run, start)
            journal.sample(stint, end, (0, 0, 10, 10))
            journal.flush(leaving=[stint], reason='absent')
        timed_run.finish(journal, run, 'stopped')
        return 'live'

    def recording(self):
        cars = [dict(self.car, id=n, samples=self.car['samples'][start:end + 1])
                for n, (start, end) in enumerate(self.spans, 1)]
        publish_tracks(self.store, 'local', self.link, dict(
            video=dict(self.video, id=self.link), start_frame=0, end_frame=self.video['frames'] - 1, cars=cars))
        return self.link

    def read(self, source):
        return self.client.get(f'/api/activities/{self.session}/vehicles?source={source}').raise_for_status().json()

    def save(self, seen, *changes, status=200, **options):
        body = dict(version=seen['version'], changes=changes, **options)
        response = self.client.patch(f"/api/activities/{self.session}/vehicles?source={seen['source']}", json=body)
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    @staticmethod
    def change(row, vehicle=None, **options):
        return dict(car=row['id'], revision=row['revision'], vehicle=vehicle, **options)

    @staticmethod
    def vehicles(state):
        return [row['vehicle_id'] for row in state['entries']]

    def test_assign_undo_and_conflict_are_the_same_for_both_inputs(self):
        for seed_source in (self.live, self.recording):
            with self.subTest(source=seed_source.__name__):
                self.check(seed_source())

    def check(self, source):
        name = f'Copper {source}'
        first = self.read(source)
        a, b, c = first['entries']
        self.assertFalse(any(row['can_undo'] or row['revision'] for row in first['entries']))

        # One batch names a new vehicle once and moves several cars to it.
        saved = self.save(first, self.change(a, 'new'), self.change(b, 'new'), new_name=name)
        copper, = [car['id'] for car in saved['identities'] if car['name'] == name]
        self.assertEqual(self.vehicles(saved), [copper, copper, c['vehicle_id']])
        self.assertEqual([row['revision'] for row in saved['entries']], [1, 1, 0])
        self.assertFalse(saved['entries'][0]['review'])

        # A second window that still shows the first read cannot save, and an overlap saves nothing.
        self.save(first, self.change(a, copper), status=409)
        self.save(saved, self.change(saved['entries'][0], 'new'), self.change(c, copper), status=409)
        self.assertEqual(self.read(source), saved)

        # A swap is checked after all its changes.
        split = self.save(saved, self.change(saved['entries'][1], 'new'), self.change(c, copper))
        silver = split['entries'][1]['vehicle_id']
        self.assertNotIn(silver, (copper, None))
        self.assertEqual(self.vehicles(split), [copper, silver, copper])
        swapped = self.save(split, self.change(split['entries'][1], copper), self.change(split['entries'][2], silver))
        self.assertEqual(self.vehicles(swapped), [copper, copper, silver])

        # Undo walks back one decision at a time and never reopens an old revision.
        back = self.save(swapped, *(self.change(row, undo=True) for row in swapped['entries'][1:]))
        self.assertEqual(self.vehicles(back), [copper, silver, copper])
        self.save(back, self.change(swapped['entries'][1], undo=True), status=409)
        back = self.save(back, *(self.change(row, undo=True) for row in back['entries'][1:]))
        self.assertEqual(self.vehicles(back), [copper, copper, c['vehicle_id']])
        back = self.save(back, *(self.change(row, undo=True) for row in back['entries'][:2]))
        for before, after in zip(first['entries'], back['entries'], strict=True):
            self.assertEqual(dict(after, revision=0), before)
        self.save(back, self.change(back['entries'][0], undo=True), status=409)

        # The one rule that differs: only a recorded track can lose its car.
        cleared = self.save(back, self.change(back['entries'][0]), status=200 if first['can_clear'] else 409)
        if first['can_clear']:
            self.assertIsNone(cleared['entries'][0]['vehicle_id'])
        self.assertEqual(first['can_clear'], source != 'live')


if __name__ == '__main__':
    unittest.main()
