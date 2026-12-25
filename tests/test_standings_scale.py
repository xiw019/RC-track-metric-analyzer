"""Session standings preserve Run order and current identities as the same media is reused."""

from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from browser_fixture import save_oval, seed
from mixed_run_fixture import seed_mixed
from src.web.api import create_api
from src.web.services.activity_catalogue import ActivityCatalogue
from src.web.services.practice_store import PracticeStore
import timed_run


class StandingsScaleTests(unittest.TestCase):
    def test_empty_catalogue_reports_missing_session(self):
        with tempfile.TemporaryDirectory() as root, patch.dict('os.environ', RC_STUDIO_DATA=root):
            app = create_api(serve_frontend=False)
            with TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)) as client:
                response = client.get('/api/activities/' + 'a' * 24 + '/standings')
                self.assertEqual(response.status_code, 404)
                self.assertIn('Session not found.', response.text)

    def read_board(self, *, recorded_only=False):
        queries = []
        transaction = ActivityCatalogue.transaction

        @contextmanager
        def trace(catalogue, **options):
            with transaction(catalogue, **options) as db:
                db.set_trace_callback(queries.append)
                yield db

        with patch.object(ActivityCatalogue, 'transaction', trace):
            board = self.client.get(self.home + '/standings').raise_for_status().json()
        if recorded_only:
            for sql in queries:
                self.assertNotRegex(sql.lower(), r"\b(stints|passages|stint_segments)\b")
        self.queries = queries
        reads = sum(sql.lstrip().upper().startswith(('SELECT', 'WITH')) for sql in queries)
        self.assertGreater(reads, 0)
        self.assertEqual(board['pending'], [])
        return board['entries'], reads

    def test_more_recordings_do_not_add_queries_or_mix_assignments(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        asset, car, video = seed(root)
        workspace, session, _, _ = seed_mixed(root)
        with patch.dict('os.environ', RC_STUDIO_DATA=str(root)):
            app = create_api(serve_frontend=False)
        self.client = self.enterContext(TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)))
        self.home = '/api/activities/' + session.id
        live, _ = self.read_board()
        self.assertEqual([row['laps'][0]['duration'] for row in live], [3, 4])
        target = live[0]
        _, version = workspace.catalogue.get(session.id)
        expected = []
        for index, action in enumerate(['assign', 'clear', 'reanalyse', 'assign', 'alias', 'unassigned']):
            session, version = workspace.import_run(session.id, asset, version)
            run = session.runs[-1]
            link = run.sources[0].id
            name = f'Camera {index}'
            save_oval(workspace.store, link, dict(car, name=name), video)
            editor = '/api/videos/' + link
            # No report is read in this Session. Laps measured at publication feed the standings.
            tracks = workspace.store.recording(link).tracks_version()
            if action in ('assign', 'clear', 'reanalyse'):
                url = f'{self.home}/vehicles?source={link}'
                key, = [row['id'] for row in self.client.get(url).raise_for_status().json()['entries']]
                vehicles = [target['vehicle_id'], None] if action == 'clear' else [target['vehicle_id']]
                for revision, vehicle in enumerate(vehicles):
                    change = dict(car=key, revision=revision, vehicle=vehicle)
                    self.client.patch(url, json=dict(version=tracks, changes=[change])).raise_for_status()
            if action == 'reanalyse':
                # Same track number in a new analysis has no confirmed vehicle.
                name = 'New measurement'
                save_oval(workspace.store, link, dict(car, name=name), video)
            if action == 'alias':
                name = 'Renamed'
                self.client.patch(editor + '/cars/' + str(car['id']), headers={'X-RC-Tracks': tracks},
                                  json=dict(name=name)).raise_for_status()
            assigned = action == 'assign'
            expected.append((run.id, link, target['vehicle'] if assigned else None,
                             target['name'] if assigned else name, not assigned))
            if index == 0:
                first, small = self.read_board()
                self.assertEqual(len(first), len(live) + 1)

        entries, large = self.read_board()
        self.assertEqual(entries[:len(first)], first)
        self.assertEqual(entries[:len(live)], live)
        recorded = entries[len(live):]
        self.assertEqual([(r['run'], r['link'], r['vehicle'], r['name'], r['review']) for r in recorded], expected)
        self.assertEqual(len(recorded[0]['laps']), 2)
        # Every link measured the same clip. Its lap keys name the link, its times and summary do not.
        times = [[(lap['number'], lap['duration'], lap['start'], lap['end']) for lap in r['laps']] for r in recorded]
        self.assertTrue(all(row == times[0] for row in times))
        self.assertTrue(all(r['summary'] == recorded[0]['summary'] for r in recorded))
        self.assertEqual(recorded[0]['summary']['laps'], 2)
        self.assertEqual(len({r['id'] for r in recorded}), len(recorded))
        for row in recorded:
            self.assertEqual(row['vehicle_id'], row['id'] if row['review'] else target['vehicle_id'])
        (workspace.home / 'videos').rename(root / 'offline')
        for samples in (workspace.home / 'studio').glob('*/tracks-*.json'):
            samples.unlink()
        self.assertEqual(self.read_board()[0], entries)
        self.assertLessEqual(large, small)

        # The only Live Run now uses its adopted camera, even with the video offline.
        mixed = session.runs[0]
        url = f'{self.home}/runs/{mixed.id}/results'
        version = self.client.get(url).raise_for_status().json()['version']
        link = mixed.sources[0].id
        self.client.put(url, json=dict(adopted=link, version=version)).raise_for_status()
        camera, *others = self.read_board(recorded_only=True)[0]
        self.assertEqual(camera['link'], link)
        self.assertEqual(others, recorded)

        # A fresh Live clock must not bring the other Run's shell history back.
        url = f'/api/activities/{session.id}/vehicles'
        edit = dict(vehicle=target['vehicle_id'], name='Copper', new_shell=True, previous_shell_revision=1)
        self.client.post(url, json=edit).raise_for_status()
        journal = PracticeStore(workspace, session.id)
        journal.prepare()
        run, stint, _ = timed_run.admit(journal, None, 0, vehicle=target['vehicle'])
        timed_run.finish(journal, run, 'stopped', leaving=[stint])
        rows, _ = self.read_board()
        self.assertEqual((rows[-1]['name'], rows[-1]['previous_shell']), ('Copper', False))
        shells, = [sql for sql in self.queries if 'SELECT id, shell FROM stints' in sql]
        self.assertIn(stint, shells)
        for old in live:
            self.assertNotIn(old['id'], shells)
