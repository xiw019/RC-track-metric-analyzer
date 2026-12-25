"""List Session summaries without inspecting unrelated media, jobs or measurements."""

from contextlib import contextmanager
from datetime import date
from pathlib import Path
import tempfile
import unittest
from unittest.mock import ANY, patch

from fastapi.testclient import TestClient

from src.domain.activity import ActivitySession
from src.web.api import create_api
from src.web.services.activity_catalogue import ActivityCatalogue
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore
import timed_run


class ActivityIndexTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch.dict('os.environ', RC_STUDIO_DATA=str(root)):
            app = create_api(desktop=True, serve_frontend=False)
        self.client = self.enterContext(TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)))
        self.ws = ActivityWorkspace(RecordingStore(root), 'local')
        self.day = date(2026, 12, 17)

    def add(self, name):
        path = self.ws.store.videos_dir('local') / (name + '.avi')
        path.touch()
        with patch('src.web.services.media.video_metadata', return_value=dict(frames=24)):
            session, _ = self.ws.import_session(name, self.day, self.ws.store.asset_id(path.name))
        return session.id, session.runs[0].sources[0].id, path

    def index(self, selected=''):
        headers = {'X-RC-Index': '1', 'X-RC-Selected': selected}
        return self.client.get('/api/activities', headers=headers).raise_for_status().json()

    def test_map_references_preserve_links_and_order_without_reading_session_details(self):
        def references():
            with patch.object(ActivityWorkspace, 'read', side_effect=AssertionError('Loaded entire library')):
                return self.client.get('/api/track-library/sources').raise_for_status().json()

        self.assertEqual(references(), [])
        key, first, path = self.add('First')
        _, _, offline = self.add('Missing')
        offline.unlink()
        asset = self.ws.store.asset_id(path.name)
        with patch('src.web.services.media.video_metadata', return_value=dict(frames=24)):
            shared, version = self.ws.import_session('Later', self.day, asset)
            shared, version = self.ws.import_run(shared.id, asset, version)
        expected = [dict(id=run.sources[0].id, session='Later', run=run.name, name=path.name)
                    for run in shared.runs]
        original = dict(id=first, session='First', run='Run 1', name=path.name)
        self.assertEqual(references(), [*expected, original])
        self.ws.catalogue.move_to_trash(shared, version, 0)
        self.assertEqual(references(), [expected[1], original])
        session, version = self.ws.catalogue.get(key)
        self.ws.catalogue.move_to_trash(session, version, None)
        self.assertEqual(references(), [expected[1]])
        path.write_bytes(b'replaced')
        self.assertEqual(references(), [])

    def test_selected_session_matches_detail_without_visiting_other_sources(self):
        self.assertEqual(self.index(), [])
        first, _, _ = self.add('First')
        last, _, _ = self.add('Last')
        full = self.client.get('/api/activities').raise_for_status().json()
        self.assertEqual([item['id'] for item in full], [last, first])
        self.assertEqual(self.index('deleted'), self.index())
        self.assertIn('runs', self.index()[0])
        visited = []
        original = RecordingStore.listing

        def listing(store, owner, **kwargs):
            visited.append(kwargs['names'])
            return original(store, owner, **kwargs)

        with patch.object(RecordingStore, 'listing', listing):
            latest, detail = self.index(first)
        self.assertEqual(visited, [{'First.avi'}])
        self.assertEqual(latest['run_count'], 1)
        self.assertNotIn('runs', latest)
        self.assertEqual(detail.pop('run_count'), 1)
        self.assertEqual(detail, full[1])
        self.assertEqual(self.client.get('/api/activities/' + first).json(), detail)
        self.assertEqual(self.client.get('/api/activities/missing').status_code, 404)
        empty = ActivitySession('a' * 24, 'Empty', self.day)
        self.ws.catalogue.save(empty)
        with patch.object(RecordingStore, 'listing', side_effect=AssertionError('unrelated media')):
            rows = self.index()
        self.assertEqual(rows[0]['run_count'], 0)
        self.assertEqual(rows[0]['runs'], [])
        self.assertEqual([r['id'] for r in rows if 'runs' in r], [empty.id])

    def test_job_identifies_the_exact_run_when_two_runs_share_one_asset(self):
        key, first, path = self.add('Shared')
        asset = self.ws.store.asset_id(path.name)
        meta = dict(frames=24, width=160, height=100)
        with patch('src.web.services.media.video_metadata', return_value=meta):
            session, _ = self.ws.import_run(key, asset, 1)
            run = session.runs[1]
            link = run.sources[0].id
            self.assertNotIn(link, (first, asset))
            recording = self.ws.store.recording('local', link)
            headers = {'X-RC-Setup': recording.setup_version(), 'X-RC-Tracks': recording.tracks_version()}
            body = dict(frame=0, cars=[dict(id=1, name='A', bbox=[24, 40, 20, 15])])
            # Hold the request at admission so the same snapshot is visible to all three reads.
            with patch('src.web.services.tracking_jobs.TrackingJobs._execute'):
                job = self.client.post('/api/videos/' + link + '/track',
                                       headers=headers, json=body).raise_for_status().json()
        self.assertEqual((job['session_id'], job['run_id'], job['video_id']), (key, run.id, link))
        self.assertEqual(self.client.get('/api/jobs').json(), [job])
        self.assertEqual(self.client.get('/api/jobs/' + job['id']).json(), job)
        self.add('Other')
        _, selected = self.index(job['session_id'])
        self.assertEqual(selected['runs'][1]['id'], job['run_id'])
        camera, = selected['runs'][1]['sources']
        self.assertEqual((camera['id'], camera['available']), (job['video_id'], True))
        path.rename(path.with_suffix('.offline'))
        detail = self.client.get('/api/activities/' + key).raise_for_status().json()
        self.assertFalse(detail['runs'][1]['sources'][0]['available'])

    def test_timing_only_run_and_offline_recording_are_preserved_for_selected_session(self):
        first, _, file = self.add('First')
        journal = PracticeStore(self.ws, first)
        journal.prepare()
        run, stint, _ = timed_run.admit(journal, None, 0)
        timed_run.finish(journal, run, 'stopped', leaving=[stint])
        self.add('Last')
        file.rename(file.with_suffix('.offline'))
        _, selected = self.index(first)
        self.assertEqual(selected.pop('run_count'), 2)
        self.assertEqual(selected, self.client.get('/api/activities/' + first).raise_for_status().json())
        video, timing = selected['runs']
        self.assertFalse(video['sources'][0]['available'])
        self.assertEqual(timing['sources'], [])
        self.assertTrue(timing['timing'])

    def test_recording_headers_never_probe_or_override_the_selected_session(self):
        _, link, _ = self.add('Other')
        selected, _, _ = self.add('Selected')
        self.add('Latest')
        headers = {'X-RC-Index': '1', 'X-RC-Selected': selected, 'X-RC-Source': link}
        with patch.object(RecordingStore, 'listing', autospec=True, return_value={}) as listing:
            response = self.client.get('/api/activities', headers=headers).raise_for_status()
        listing.assert_called_once_with(ANY, 'local', names={'Selected.avi'})
        self.assertNotIn('X-RC-Source', response.headers['Vary'])
        self.assertEqual([row['id'] for row in response.json() if 'runs' in row], [selected])

    def test_full_index_and_detail_take_one_catalogue_snapshot_and_preserve_hints(self):
        first, _, _ = self.add('First')
        self.add('Last')
        opened = []
        transaction = ActivityCatalogue.transaction

        @contextmanager
        def counted(catalogue, **options):
            opened.append(options)
            with transaction(catalogue, **options) as db:
                yield db

        with patch.object(ActivityCatalogue, 'transaction', counted):
            self.index(first)
            self.client.get('/api/activities/' + first).raise_for_status()
            self.client.get('/api/activities').raise_for_status()
        self.assertEqual(opened, [{}, {}, {}])
        response = self.client.get('/api/activities', headers={'X-RC-Index': '1', 'X-Check-Libraries': '1'})
        self.assertIn('no-store', response.headers['Cache-Control'])
        self.assertIn('X-RC-Index', response.headers['Vary'])
        self.assertIn('X-Events-Version', response.headers)
        self.assertIn('X-Tracks-Version', response.headers)
