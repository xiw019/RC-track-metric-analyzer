"""List Session summaries without inspecting unrelated media, jobs or measurements."""

from contextlib import contextmanager
from datetime import date
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.domain.activity import ActivitySession
from src.web.api import create_api
from src.web.services.activity_catalogue import ActivityCatalogue
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore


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

    def index(self, selected='', jobs=()):
        headers = [('X-RC-Index', '1'), ('X-RC-Selected', selected)]
        headers.extend(('X-RC-Source', job) for job in jobs)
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

    def test_recovery_prefers_first_available_pinned_link_and_never_a_raw_asset(self):
        first, link, original = self.add('First')
        second, other, offline = self.add('Second')
        third, _, _ = self.add('Third')

        def loaded(jobs):
            return [row['id'] for row in self.index(third, jobs) if 'runs' in row]

        self.assertEqual(loaded([other, link]), [second])
        self.assertEqual(loaded([link + ', ' + other]), [first])
        offline.rename(offline.with_suffix('.moved'))
        self.assertEqual(loaded(['missing, ' + other, link]), [first])
        self.assertEqual(loaded([self.ws.store.asset_id(original.name), other]), [third])

    def test_timing_only_run_and_offline_recording_are_preserved_for_selected_session(self):
        first, _, file = self.add('First')
        journal = PracticeStore(self.ws, first)
        journal.prepare()
        run, stint, _ = journal.admit(None, 0, {})
        journal.flush(leaving=[stint], reason='stopped', run=run)
        self.add('Last')
        file.rename(file.with_suffix('.offline'))
        _, selected = self.index(first)
        self.assertEqual(selected.pop('run_count'), 2)
        self.assertEqual(selected, self.client.get('/api/activities/' + first).raise_for_status().json())
        video, timing = selected['runs']
        self.assertFalse(video['sources'][0]['available'])
        self.assertEqual(timing['sources'], [])
        self.assertTrue(timing['timing'])

    def test_source_removed_during_probe_cannot_override_requested_session(self):
        first, link, _ = self.add('First')
        selected, _, _ = self.add('Selected')
        self.add('Latest')
        original = RecordingStore.listing

        def remove_during_lookup(store, owner, **kwargs):
            if kwargs['names'] == {'First.avi'}:
                session, version = self.ws.catalogue.get(first)
                self.ws.catalogue.move_to_trash(session, version, None)
            return original(store, owner, **kwargs)

        with patch.object(RecordingStore, 'listing', remove_during_lookup):
            rows = self.index(selected, [link])
        self.assertNotIn(first, [row['id'] for row in rows])
        self.assertEqual([row['id'] for row in rows if 'runs' in row], [selected])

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
