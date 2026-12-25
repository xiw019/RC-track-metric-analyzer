"""A recording view alone cannot authorize access to a Run's report."""

from contextlib import closing
from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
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
from run_fixture import publish_tracks, save_setup
import timed_run


class RunSourceOwnershipTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch.dict('os.environ', RC_STUDIO_DATA=str(root)):
            app = create_api(desktop=True, serve_frontend=False)
        self.client = self.enterContext(TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)))
        store = RecordingStore(root)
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
            publish_tracks(store, 'local', key, report)
        self.link = session.runs[0].sources[0]
        self.recording = store.recording('local', self.link.id)
        self.folder = self.recording.folder
        self.headers = {'X-RC-Session': session.id, 'X-RC-Run': runs[0].id, 'X-RC-Source': self.link.id}
        self.corners = dict(points=[[5, 5], [85, 5], [85, 45], [5, 45]], width=2, height=1)

    def move_link(self):
        with self.catalogue.transaction(write=True) as db:
            db.execute('UPDATE run_sources SET run=?, position=2 WHERE id=?',
                       (self.session.runs[1].id, self.link.id))

    def samples(self):
        return self.recording.tracks_file(self.recording.analysis().id)

    def saved_work(self):
        """Every saved fact of both links: studio files, setups, analyses, names and laps."""
        files = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.folder.parent.rglob('*') if p.is_file()}
        # Read beside the application, so a damaged catalogue can still be compared.
        with closing(sqlite3.connect(self.catalogue.path)) as db:
            rows = [db.execute(f'SELECT * FROM {table} ORDER BY 1, 2, 3').fetchall()
                    for table in ('setup', 'analysis', 'analysis_track', 'lap')]
        return files, rows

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

    def setup_headers(self):
        self.enterContext(patch('src.web.services.media.video_metadata',
                                return_value=dict(frames=24, width=128, height=90, fps=20)))
        opened = self.client.get(self.urls[0], headers=self.headers).raise_for_status()
        return {**self.headers, 'X-RC-Setup': opened.headers['X-RC-Setup']}

    def test_setup_is_bound_to_the_link_and_independent_of_tracks(self):
        url, other = self.urls
        opened = self.setup_headers()
        token = opened['X-RC-Setup']
        tracks = self.client.get(url + '/results').headers['X-RC-Tracks']
        before = self.saved_work()
        for headers in ({}, self.headers, {'X-RC-Setup': tracks}, {'X-RC-Setup': 'none'}):
            self.assert_setup_conflict(self.client.put(url + '/calibration', headers=headers,
                                                       json=self.corners))
        self.assertEqual(self.saved_work(), before)
        peer = self.store.recording('local', self.session.runs[1].sources[0].id)
        untouched = peer.setup()
        saved = self.client.put(url + '/calibration', headers=opened, json=self.corners).raise_for_status()
        next_token = saved.headers['X-RC-Setup']
        self.assertNotEqual(next_token, token)
        # A version only means something for the link it was read from.
        gate = {'finish': []}
        self.assert_setup_conflict(self.client.put(other + '/timing', headers={'X-RC-Setup': next_token}, json=gate))
        claimed = self.client.put(other + '/timing', headers={**self.headers, 'X-RC-Setup': token}, json=gate)
        self.assertEqual(claimed.status_code, 404)
        self.assertEqual(peer.setup(), untouched)
        self.assertEqual(self.client.get(other).headers['X-RC-Setup'], untouched.version)
        self.assertEqual(next_token, self.client.get(url).headers['X-RC-Setup'])
        self.assertEqual(tracks, self.client.get(url + '/results').headers['X-RC-Tracks'])
        self.client.patch(url + '/cars/1', headers={'X-RC-Tracks': tracks},
                          json={'name': 'Copper'}).raise_for_status()
        self.assertEqual(next_token, self.client.get(url).headers['X-RC-Setup'])
        before = self.saved_work()
        self.assert_setup_conflict(self.client.delete(url + '/lens', headers=opened))
        self.assert_setup_conflict(self.client.put(url + '/calibration', headers=opened,
                                                   json=dict(self.corners, width=3)))
        self.assertEqual(self.saved_work(), before)

    def test_previews_require_the_displayed_setup_before_projecting(self):
        url = self.urls[0]
        opened = self.setup_headers()
        self.client.put(url + '/calibration', headers=opened, json=self.corners).raise_for_status()
        with patch('src.web.services.overhead.TrackPlane') as plane:
            for path in ('/limits?detect=true', '/overhead'):
                for headers in (self.headers, opened):
                    self.assert_setup_conflict(self.client.get(url + path, headers=headers))
        plane.assert_not_called()

    def test_peer_edit_during_render_rejects_the_old_projection(self):
        url = self.urls[0]
        headers = self.setup_headers()
        for width, path in enumerate(('/limits', '/overhead'), 2):
            saved = self.client.put(url + '/calibration', headers=headers,
                                    json=dict(self.corners, width=width)).raise_for_status()
            headers['X-RC-Setup'] = saved.headers['X-RC-Setup']

            def render(data, *args, **kwargs):
                edit = self.client.put(url + '/calibration', headers=headers,
                                       json=dict(self.corners, width=width + 1)).raise_for_status()
                self.assertNotEqual(edit.headers['X-RC-Setup'], headers['X-RC-Setup'])
                data['bird'] = {}

            with patch('src.web.services.overhead.TrackPlane') as plane, \
                    patch('src.web.services.overhead.mask_origin', return_value=[0, 0]):
                plane.return_value.render.side_effect = render
                self.assert_setup_conflict(self.client.get(url + path, headers=headers))
                plane.return_value.render.assert_called_once()
            headers['X-RC-Setup'] = self.client.get(url).headers['X-RC-Setup']

    def test_changed_lens_rejects_stale_tiles_before_fitting(self):
        headers = self.setup_headers()
        save_setup(self.store, 'local', self.link.id, lens={'rms': 0.2})
        corners = [(0, 0), (4, 0), (4, 2), (0, 2)]
        indices = corners + [(x, y) for x in range(1, 4) for y in range(3)]
        tiles = [[5 + x * 20, 5 + y * 20, x, y] for x, y in indices]
        body = dict(self.corners, use_grid=False, tile_points=tiles)
        with patch('src.web.routes.calibration.fit_tiles') as fit:
            stale = self.client.put(self.urls[0] + '/calibration', headers=headers, json=body)
        self.assert_setup_conflict(stale)
        fit.assert_not_called()

    def test_late_lens_cannot_clear_new_manual_limits(self):
        headers = self.setup_headers()
        url = self.urls[0]
        mask = dict(outer=[[0, 0], [2, 0], [2, 1], [0, 1]], holes=[])

        def draw_limits(*args):
            self.client.put(url + '/calibration', headers=headers,
                            json=dict(self.corners, drive_mask=mask)).raise_for_status()
            return {'rms': 0.1}

        with patch('src.web.routes.recordings.calibrate_video', side_effect=draw_limits) as calibrate:
            late = self.client.post(url + '/lens', headers=headers, files={'file': ('test.avi', b'video')})
        calibrate.assert_called_once()
        self.assert_setup_conflict(late)
        current = self.client.get(url).json()
        self.assertIsNone(current['lens'])
        self.assertEqual(current['calibration']['drive_mask'], mask)
        self.assertFalse(list(self.folder.glob('cal-*.avi')))

    def test_backfill_only_returns_a_version_for_its_own_publication(self):
        url = self.urls[0]
        save_setup(self.store, 'local', self.link.id, calibration=self.corners)
        headers = self.setup_headers()
        check = url + '/calibration/backfill-limits'

        def clear_limits(*args):
            self.client.put(url + '/calibration', headers=headers, json=self.corners).raise_for_status()
            raise ValueError('No outline')

        with patch('src.web.services.media.read_frame', side_effect=clear_limits) as detect:
            for _ in range(2):
                skipped = self.client.post(check, headers=headers, json=self.corners).raise_for_status()
                self.assertIsNone(skipped.json())
                self.assertNotIn('X-RC-Setup', skipped.headers)
        detect.assert_called_once()
        self.assertTrue(self.client.get(url).json()['calibration']['limits_checked'])
        save_setup(self.store, 'local', self.link.id, calibration=self.corners)
        reopened = self.client.get(url)
        self.assertNotEqual(reopened.headers['X-RC-Setup'], headers['X-RC-Setup'])
        headers['X-RC-Setup'] = reopened.headers['X-RC-Setup']
        with patch('src.web.services.media.read_frame', side_effect=ValueError):
            saved = self.client.post(check, headers=headers, json=self.corners).raise_for_status()
        self.assertTrue(saved.json()['limits_checked'])
        self.assertNotEqual(saved.headers['X-RC-Setup'], headers['X-RC-Setup'])
        self.assertEqual(saved.headers['X-RC-Setup'], self.client.get(url).headers['X-RC-Setup'])

    def test_late_projection_save_cannot_hide_a_new_finish(self):
        url = self.urls[0]
        gate = dict(finish=[[15, 12], [15, 35]], finish_reference=4)
        headers = self.setup_headers()

        def save_gate(*args):
            self.client.put(url + '/timing', headers=headers, json=gate).raise_for_status()
            raise ValueError('No automatic limits')

        with patch('src.web.services.media.read_frame', side_effect=save_gate) as read:
            late = self.client.put(url + '/calibration?auto_limits=true', headers=headers,
                                   json=self.corners)
        read.assert_called_once()
        self.assert_setup_conflict(late)
        current = self.client.get(url).json()
        self.assertIsNone(current['calibration'])
        self.assertEqual(current['timing'], gate)

    def assert_setup_conflict(self, response):
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(response.headers['X-RC-Conflict'], 'setup')

    def test_calibration_resolves_the_selected_recording_once_per_request(self):
        url = self.urls[0] + '/calibration'
        headers = self.setup_headers()
        with patch.object(RecordingStore, '_scan', autospec=True, side_effect=RecordingStore._scan) as scan:
            saved = self.client.put(url, json=self.corners, headers=headers)
            self.assertEqual(saved.status_code, 200, saved.text)
            scan.assert_called_once()
            scan.reset_mock()
            headers['X-RC-Setup'] = saved.headers['X-RC-Setup']
            checked = self.client.post(url + '/backfill-limits', json=saved.json(), headers=headers)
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
        save_setup(self.store, 'local', self.link.id, lens={'rms': 0.2})
        self.move_link()
        url = self.urls[0]
        before = self.saved_work()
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
        self.assertEqual(self.saved_work(), before)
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

        before = self.saved_work()
        headers = self.setup_headers()
        with patch('src.web.services.media.read_frame', side_effect=move_during_detection) as decode:
            response = self.client.put(self.urls[0] + '/calibration?auto_limits=true',
                                       headers=headers, json=self.corners)
        decode.assert_called_once()
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.saved_work(), before)

    def assert_report(self, index):
        response = self.client.get(self.urls[index] + '/results')
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['cars'][0]['name'], self.session.runs[index].name)

    def assert_unavailable(self):
        before = self.saved_work()
        url = self.urls[0]
        results = self.client.get(url + '/results')
        export = self.client.get(url + '/export/json')
        rename = self.client.patch(url + '/cars/1', json=dict(name='Wrong Run'))
        for response in (results, export, rename):
            self.assertIn(response.status_code, (404, 503), response.request.url)
        self.assertEqual(self.saved_work(), before)

    def test_view_without_its_run_cannot_read_or_rename_a_report(self):
        self.assert_report(0)
        # Simulate external damage. Application writes must keep foreign keys enabled.
        with closing(sqlite3.connect(self.catalogue.path)) as db, db:
            db.execute('PRAGMA foreign_keys=OFF')
            db.execute('DELETE FROM runs WHERE id=?', (self.session.runs[0].id,))
            self.assertIsNotNone(db.execute('SELECT 1 FROM recording_views WHERE id=?', (self.link.id,)).fetchone())
        self.assert_unavailable()
        self.assert_report(1)

    def test_incomplete_bounds_cannot_be_inferred_from_one_car(self):
        source = self.store.report_source('local', self.session.id, self.session.runs[0].id, self.link.id)
        raw = json.loads(self.samples().read_bytes())
        raw['cars'][0]['samples'] = [dict(frame=5), dict(frame=14)]
        current = publish_tracks(self.store, 'local', self.link.id, raw)
        for field in ('start_frame', 'end_frame'):
            with self.subTest(field=field):
                partial = {k: v for k, v in raw.items() if k != field}
                self.assert_mismatch(publish_tracks, self.store, 'local', self.link.id, partial)
                self.assertEqual(source.analysis().id, current)
                self.assertEqual(source.read_tracks(), raw)
                # The same samples damaged on disk after their publication.
                self.samples().write_text(json.dumps(partial))
                self.assert_mismatch(source.read_tracks)
                self.samples().write_text(json.dumps(raw))

    def assert_mismatch(self, call, *args):
        with self.assertRaises(HTTPException) as error:
            call(*args)
        self.assertEqual(error.exception.status_code, 409)

    def test_saved_observations_must_be_inside_both_inclusive_clip_bounds(self):
        source = self.store.report_source('local', self.session.id, self.session.runs[0].id, self.link.id)
        raw = json.loads(self.samples().read_bytes())
        for frame in (4, 15, 3, 16):
            with self.subTest(frame=frame):
                raw['cars'][0]['samples'] = [dict(frame=frame)]
                if frame in (4, 15):
                    publish_tracks(self.store, 'local', self.link.id, raw)
                    self.assertEqual(source.read_tracks(), raw)
                else:
                    current = source.analysis()
                    self.assert_mismatch(publish_tracks, self.store, 'local', self.link.id, raw)
                    self.assertEqual(source.analysis(), current)
                    self.assertEqual(source.read_tracks()['cars'][0]['samples'], [dict(frame=15)])
                    self.samples().write_text(json.dumps(raw))
                    self.assert_mismatch(source.read_tracks)
                    raw['cars'][0]['samples'] = [dict(frame=15)]
                    self.samples().write_text(json.dumps(raw))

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
        path = self.samples()
        report = json.loads(path.read_bytes())
        url = self.urls[0]
        for change in (dict(start_frame=3), dict(end_frame=16),
                       dict(cars=[dict(id=1, name='Other', samples=[dict(frame=16)])])):
            with self.subTest(change=change):
                # Samples are validated at publication. Damage the committed file afterwards.
                path.write_text(json.dumps(dict(report, **change)))
                before = path.read_bytes()
                for _ in range(2):
                    self.assertEqual(self.client.get(url + '/results').status_code, 409)
                    self.assertEqual(self.client.get(url + '/export/csv').status_code, 409)
                    # A rename stores only a display name. It neither reads nor repairs the samples.
                    token = self.recording.tracks_version()
                    rename = self.client.patch(url + '/cars/1', headers={'X-RC-Tracks': token},
                                               json=dict(name='Wrong'))
                    self.assertEqual(rename.status_code, 200)
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(self.samples(), path)
                self.assert_report(1)

    def test_linked_samples_and_studio_folders_are_not_followed(self):
        url = self.urls[0]
        path = self.samples()
        real = path.with_name('elsewhere.json')
        path.replace(real)
        try:
            path.symlink_to(real)
        except OSError:
            self.skipTest('Symbolic links are unavailable.')
        self.assertEqual(self.client.get(url + '/results').status_code, 409)
        self.assertEqual(self.client.get(url + '/export/json').status_code, 409)
        path.unlink()
        real.replace(path)
        self.assert_report(0)
        saved = '/api/activities/{}/runs/{}/sources/{}/summary'.format(*self.headers.values())
        self.client.get(saved).raise_for_status()
        (self.folder / 'report-motion.npz').symlink_to(real)
        self.assertEqual(self.client.get(saved).status_code, 404)
        (self.folder / 'report-motion.npz').unlink()
        self.client.get(saved).raise_for_status()
        # The other Run's folder must not stand in for this one.
        real = self.folder.with_name('moved')
        self.folder.replace(real)
        self.folder.symlink_to(self.folder.with_name(self.session.runs[1].sources[0].id), target_is_directory=True)
        self.assertEqual(self.client.get(saved).status_code, 404)
        self.assert_report(1)

    def test_rebinding_during_measurement_discards_the_result(self):
        def move(tracks, *args, **kwargs):
            with self.catalogue.transaction(write=True) as db:
                db.execute('UPDATE run_sources SET run=?, position=2 WHERE id=?',
                           (self.session.runs[1].id, self.link.id))
            return tracks

        with patch('src.web.services.result_service.analyse', side_effect=move) as measured:
            self.assertEqual(self.client.get(self.urls[0] + '/results').status_code, 404)
        measured.assert_called_once()

    def test_two_editors_saving_from_one_revision_produce_exactly_one_conflict(self):
        url = self.urls[0]
        headers = self.setup_headers()
        start = threading.Barrier(2)
        responses = {}

        def save(width):
            start.wait(10)
            responses[width] = self.client.put(url + '/calibration', headers=headers,
                                               json=dict(self.corners, width=width))

        editors = [threading.Thread(target=save, args=(width,)) for width in (2, 3)]
        for editor in editors:
            editor.start()
        for editor in editors:
            editor.join(30)
        (width, saved), = [item for item in responses.items() if item[1].status_code == 200]
        lost, = [r for r in responses.values() if r is not saved]
        self.assert_setup_conflict(lost)
        current = self.client.get(url)
        self.assertEqual(current.headers['X-RC-Setup'], saved.headers['X-RC-Setup'])
        self.assertEqual(self.recording.setup().revision, 1)
        self.assertEqual(current.json()['calibration']['width'], width)
        self.assertEqual(saved.json()['width'], width)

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
        run, stint, _ = timed_run.admit(timing, None, 1)
        timed_run.finish(timing, run, 'absent', lap=(stint, 1, 4, 3), leaving=[stint])
        other = ActivitySession('c' * 24, 'Other', self.session.date)
        self.catalogue.save(other)
        move = 'UPDATE runs SET session=? WHERE id=?'
        with self.assertRaises(CatalogueUnavailable), self.catalogue.transaction(write=True) as db:
            db.execute(move, (other.id, run))
        # Inject a broken parent outside the application to exercise the read guard too.
        with closing(sqlite3.connect(self.catalogue.path)) as db, db:
            db.execute('PRAGMA foreign_keys=OFF')
            db.execute(move, (other.id, run))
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
