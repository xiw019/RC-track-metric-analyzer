"""A recording view alone cannot authorize access to a Run's report."""

from contextlib import closing
from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.domain.activity import ActivitySession, Run
from src.web.api import create_api
from src.web.services.activity_catalogue import CatalogueUnavailable
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore


class RunSourceOwnershipTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch.dict('os.environ', RC_STUDIO_DATA=str(root)):
            app = create_api(desktop=True, serve_frontend=False)
        self.client = self.enterContext(TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)))
        store = RecordingStore(root, require_run=True)
        self.store = store
        workspace = ActivityWorkspace(store, 'local')
        self.catalogue = workspace.catalogue
        video = store.videos_dir('local') / 'Oval.avi'
        video.touch()
        asset = store.asset_id(video.name)
        runs = (Run('1' * 24, 'First'), Run('2' * 24, 'Second'))
        session = ActivitySession('a' * 24, 'Practice', date(2026, 12, 17), runs=runs)
        version = self.catalogue.save(session)
        with patch('src.web.services.media.video_metadata', return_value=dict(frames=24)):
            for run in runs:
                session, version = workspace.attach(session.id, run.id, asset, 4, 15, version)
        self.session, self.version = session, version
        self.urls = []
        for run in session.runs:
            key = run.sources[0].id
            self.urls.append('/api/videos/' + key)
            report = dict(video=dict(id=key, fps=20), start_frame=4, end_frame=15,
                          cars=[dict(id=1, name=run.name, samples=[])])
            store.atomic_json(store.artifact('local', key, 'tracks.json'), report)
        self.link = session.runs[0].sources[0]
        self.report = workspace.home / 'studio' / self.link.id / 'tracks.json'
        self.headers = {'X-RC-Session': session.id, 'X-RC-Run': runs[0].id, 'X-RC-Source': self.link.id}

    def move_link(self):
        with self.catalogue.transaction(write=True) as db:
            db.execute('UPDATE run_sources SET run=?, position=2 WHERE id=?',
                       (self.session.runs[1].id, self.link.id))

    def work_files(self):
        studio = self.report.parent.parent
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in studio.rglob('*') if p.is_file()}

    def test_editor_reads_confirm_all_three_ids_without_changing_the_payload(self):
        with patch('src.web.services.media.video_metadata', return_value=dict(frames=24)):
            for suffix in ('', '/results'):
                with self.subTest(suffix=suffix):
                    url = self.urls[0] + suffix
                    original = self.client.get(url)
                    scoped = self.client.get(url, headers=self.headers)
                    self.assertEqual(original.status_code, 200)
                    self.assertEqual(scoped.status_code, 200)
                    self.assertEqual(scoped.json(), original.json())
                    for key, value in self.headers.items():
                        self.assertEqual(scoped.headers.get(key), value)

    def test_editor_rejects_incomplete_and_mismatched_addresses(self):
        second = self.session.runs[1]
        for field, wrong in zip(self.headers, ('c' * 24, second.id, second.sources[0].id)):
            partial = self.headers.copy()
            partial.pop(field)
            for headers in (partial, {field: self.headers[field]}, {**self.headers, field: wrong}):
                with self.subTest(headers=headers):
                    response = self.client.get(self.urls[0] + '/results', headers=headers)
                    self.assertEqual(response.status_code, 404)

    def test_calibration_resolves_the_selected_recording_once_per_request(self):
        url = self.urls[0] + '/calibration'
        meta = dict(frames=24, width=128, height=90, fps=20)
        body = dict(points=[[5, 5], [85, 5], [85, 45], [5, 45]], width=2, height=1)
        with patch('src.web.services.media.video_metadata', return_value=meta), \
                patch.object(RecordingStore, '_scan', autospec=True, side_effect=RecordingStore._scan) as scan:
            saved = self.client.put(url, json=body, headers=self.headers)
            self.assertEqual(saved.status_code, 200, saved.text)
            scan.assert_called_once()
            scan.reset_mock()
            checked = self.client.post(url + '/backfill-limits', json=saved.json(), headers=self.headers)
            self.assertEqual(checked.status_code, 200, checked.text)
            self.assertIsNone(checked.json())
            scan.assert_called_once()

    def test_metadata_rechecks_the_run_after_reading_camera_info(self):
        def move_during_camera_read(path):
            self.move_link()
            return None

        with patch('src.web.services.media.video_metadata', return_value=dict(frames=24)), \
                patch('src.web.routes.recordings.camera_info', side_effect=move_during_camera_read) as camera:
            response = self.client.get(self.urls[0], headers=self.headers)
        camera.assert_called_once()
        self.assertEqual(response.status_code, 404)

    def test_reparented_link_rejects_the_original_editor_before_writes_or_tracking(self):
        self.move_link()
        url = self.urls[0]
        self.report.with_name('lens.json').write_text('{}')
        before = self.work_files()
        meta = dict(frames=24, width=128, height=90, fps=20)
        calibration = dict(points=[[5, 5], [85, 5], [85, 45], [5, 45]], width=2, height=1)
        track = dict(frame=4, cars=[dict(id=1, name='Test', bbox=[5, 5, 10, 10])])
        requests = [
            ('GET', '', None),
            ('GET', '/results', None),
            ('PATCH', '/cars/1', dict(name='Stale')),
            ('DELETE', '/lens', None),
            ('PUT', '/timing', dict(finish=[[5, 5], [5, 20]])),
            ('PUT', '/calibration', calibration),
            ('POST', '/calibration/backfill-limits', calibration),
            ('POST', '/track', track),
            ('POST', '/recover', {}),
        ]
        with patch('src.web.services.media.video_metadata', return_value=meta), \
                patch('src.web.services.tracking_jobs.TrackingJobs.enqueue', return_value={}) as enqueue:
            for method, suffix, body in requests:
                with self.subTest(suffix=suffix):
                    response = self.client.request(method, url + suffix, headers=self.headers, json=body)
                    self.assertEqual(response.status_code, 404)
            enqueue.assert_not_called()
        self.assertEqual(self.work_files(), before)
        current = {**self.headers, 'X-RC-Run': self.session.runs[1].id}
        token = self.client.get(url + '/results', headers=current).headers['X-RC-Tracks']
        rename = self.client.patch(url + '/cars/1', headers={**current, 'X-RC-Tracks': token}, json=dict(name='New'))
        self.assertEqual(rename.status_code, 200)
        self.assertEqual(self.client.get(url + '/results', headers=current).json()['cars'][0]['name'], 'New')
        self.assert_report(1)

    def test_reparenting_during_limit_detection_cannot_publish_calibration(self):
        def move_during_detection(*args):
            self.move_link()
            raise ValueError('No outline found')

        before = self.work_files()
        meta = dict(frames=24, width=128, height=90, fps=20)
        body = dict(points=[[5, 5], [85, 5], [85, 45], [5, 45]], width=2, height=1)
        with patch('src.web.services.media.video_metadata', return_value=meta), \
                patch('src.web.services.media.read_frame', side_effect=move_during_detection) as decode:
            response = self.client.put(self.urls[0] + '/calibration?auto_limits=true',
                                       headers=self.headers, json=body)
        decode.assert_called_once()
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.work_files(), before)

    def assert_report(self, index):
        response = self.client.get(self.urls[index] + '/results')
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['cars'][0]['name'], self.session.runs[index].name)

    def assert_unavailable(self):
        original = self.report.read_bytes()
        url = self.urls[0]
        results = self.client.get(url + '/results')
        export = self.client.get(url + '/export/json')
        rename = self.client.patch(url + '/cars/1', json=dict(name='Wrong Run'))
        for response in (results, export, rename):
            self.assertIn(response.status_code, (404, 503), response.request.url)
        self.assertEqual(self.report.read_bytes(), original)

    def test_view_without_its_run_cannot_read_or_rename_a_report(self):
        self.assert_report(0)
        # Simulate external damage. Application writes must keep foreign keys enabled.
        with closing(sqlite3.connect(self.catalogue.path)) as db, db:
            db.execute('PRAGMA foreign_keys=OFF')
            db.execute('DELETE FROM runs WHERE id=?', (self.session.runs[0].id,))
            self.assertIsNotNone(db.execute('SELECT 1 FROM recording_views WHERE id=?', (self.link.id,)).fetchone())
        self.assert_unavailable()
        self.assert_report(1)

    def test_view_must_match_the_link_asset_and_inclusive_frame_bounds(self):
        for change in [dict(asset_id='e' * 24), dict(start_frame=3), dict(end_frame=16)]:
            with self.subTest(change=change):
                altered = replace(self.link, **change)
                with self.catalogue.transaction(write=True) as db:
                    db.execute('UPDATE run_sources SET asset_id=?, start_frame=?, end_frame=? WHERE id=?',
                               (altered.asset_id, altered.start_frame, altered.end_frame, altered.id))
                self.assert_unavailable()
                self.assert_report(1)

    def test_two_runs_cannot_claim_the_same_recording_link(self):
        with self.catalogue.transaction(write=True) as db:
            with self.assertRaisesRegex(sqlite3.IntegrityError, r'UNIQUE constraint failed: run_sources\.id'):
                db.execute("""INSERT INTO run_sources (id, run, position, asset_id, kind, start_frame, end_frame)
                    VALUES (?, ?, 2, ?, 'video', 8, 12)""",
                           (self.link.id, self.session.runs[1].id, self.link.asset_id))
        self.assert_report(0)
        self.assert_report(1)

    def test_catalogue_rejects_new_orphans_at_each_level(self):
        missing = 'c' * 24
        with self.catalogue.transaction(write=True) as db:
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'FOREIGN KEY'):
                db.execute("INSERT INTO runs (id, session, position, name, notes) VALUES (?, ?, 0, 'Run', '')",
                           ('d' * 24, missing))
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'FOREIGN KEY'):
                db.execute("""INSERT INTO run_sources (id, run, position, asset_id, kind)
                    VALUES (?, ?, 0, ?, 'video')""", ('e' * 24, missing, self.link.asset_id))
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'FOREIGN KEY'):
                db.execute("""INSERT INTO recording_views (id, asset_id, name, size, modified, first, last)
                    SELECT ?, asset_id, name, size, modified, first, last FROM recording_views WHERE id=?""",
                           (missing, self.link.id))
            self.assertEqual(db.execute('PRAGMA foreign_key_check').fetchall(), [])

    def test_in_flight_read_rechecks_the_run_even_if_the_view_did_not_change(self):
        recording = self.store.recording('local', self.link.id)
        with self.catalogue.transaction(write=True) as db:
            db.execute('UPDATE run_sources SET run=?, position=2 WHERE id=?', (self.session.runs[1].id, self.link.id))
        with self.assertRaises((HTTPException, CatalogueUnavailable)) as changed:
            recording.verify_current()
        if isinstance(changed.exception, HTTPException):
            self.assertEqual(changed.exception.status_code, 404)

    def test_correct_id_cannot_expand_a_saved_clip_into_another_run(self):
        report = json.loads(self.report.read_bytes())
        for change in (dict(start_frame=3), dict(end_frame=16),
                       dict(cars=[dict(id=1, name='Other', samples=[dict(frame=16)])])):
            with self.subTest(change=change):
                self.store.atomic_json(self.report, dict(report, **change))
                before = self.report.read_bytes()
                url = self.urls[0]
                self.assertEqual(self.client.get(url + '/results').status_code, 409)
                self.assertEqual(self.client.get(url + '/export/csv').status_code, 409)
                token = self.store.recording('local', self.link.id).tracks_version()
                rename = self.client.patch(url + '/cars/1', headers={'X-RC-Tracks': token}, json=dict(name='Wrong'))
                self.assertEqual(rename.status_code, 409)
                self.assertEqual(self.report.read_bytes(), before)
                self.assert_report(1)

    def test_rebinding_during_measurement_discards_the_result(self):
        def move(tracks, *args, **kwargs):
            with self.catalogue.transaction(write=True) as db:
                db.execute('UPDATE run_sources SET run=?, position=2 WHERE id=?',
                           (self.session.runs[1].id, self.link.id))
            return tracks

        with patch('src.web.services.result_service.analyse', move):
            self.assertEqual(self.client.get(self.urls[0] + '/results').status_code, 404)

    def test_renaming_a_session_does_not_rewrite_runs_links_or_stamps(self):
        with self.catalogue.transaction(write=True) as db:
            for table in ('runs', 'run_sources', 'recording_views'):
                for op in ('INSERT', 'UPDATE', 'DELETE'):
                    db.execute(f"""CREATE TRIGGER guard_{table}_{op} BEFORE {op} ON {table}
                        BEGIN SELECT RAISE(ABORT, 'Unrelated write'); END""")
        changed = replace(self.session, name='Race')
        version = self.catalogue.save(changed, self.version)
        self.assertEqual(self.catalogue.get(changed.id), (changed, version))
        self.assert_report(0)

    def test_timing_cannot_follow_a_run_into_another_session(self):
        workspace = ActivityWorkspace(self.store, 'local')
        timing = PracticeStore(workspace, self.session.id)
        timing.prepare()
        run, stint, _ = timing.admit(None, 1, {})
        timing.flush(lap=(stint, 1, 4, 3), leaving=[stint], reason='absent', run=run)
        other = ActivitySession('c' * 24, 'Other', self.session.date)
        self.catalogue.save(other)
        with self.catalogue.transaction(write=True) as db:
            db.execute('UPDATE runs SET session=? WHERE id=?', (other.id, run))
        items = self.client.get('/api/activities').json()
        moved, = next(s['runs'] for s in items if s['id'] == other.id)
        self.assertEqual(moved['id'], run)
        self.assertNotIn('timing', moved)
        for key in (other.id, self.session.id):
            self.assertEqual(self.client.get(f'/api/practice/{key}/runs/{run}').status_code, 404)
            self.assertEqual(self.client.get(f'/api/practice/{key}/laps').json()['laps'], [])

    def test_new_library_neither_adopts_nor_writes_the_document_store(self):
        workspace = ActivityWorkspace(self.store, 'fresh')
        workspace.home.mkdir()
        old = workspace.home / 'activities.sqlite3'
        old.write_bytes(b'original library')
        self.assertEqual(workspace.catalogue.activities(), [])
        session = ActivitySession('b' * 24, 'Test', self.session.date)
        workspace.catalogue.save(session)
        self.assertEqual(workspace.catalogue.activities(), [(session, 1)])
        self.assertEqual(old.read_bytes(), b'original library')

    def test_shared_file_survives_reorder_trash_and_restore(self):
        session = replace(self.session, name='Renamed', runs=self.session.runs[::-1])
        version = self.catalogue.save(session, self.version)
        self.assert_report(0)
        self.assert_report(1)
        entry, _ = self.catalogue.move_to_trash(session, version, 1)
        self.assert_unavailable()
        self.assert_report(1)
        self.catalogue.restore(entry)
        self.assert_report(0)
        self.assert_report(1)
