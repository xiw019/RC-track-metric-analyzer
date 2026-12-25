"""Every report read must honor the evidence and ownership checks of the first one."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from browser_fixture import measured_run, seed
from src.core.bird import TrackPlane
from src.web.api import create_api
from src.web.services import result_service
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.recording_store import RecordingStore, ReportSource
from run_fixture import publish_tracks, save_setup


class ReportReopenTests(unittest.TestCase):
    def setUp(self):
        self.open()

    def open(self, measured=True):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        asset, car, video = seed(root)
        # Measuring adds fields to the samples. Keep them as the tracker wrote them.
        self.samples = json.dumps(dict(video=video, start_frame=0, end_frame=video['frames'] - 1, cars=[car]))
        if measured:
            measured_run(root, asset, car, video)
        self.store = RecordingStore(root)
        workspace = ActivityWorkspace(self.store, 'local')
        if not measured:
            workspace.import_session('Oval practice', date(2026, 12, 17), asset)
        self.catalogue = workspace.catalogue
        (self.session, self.version), = self.catalogue.activities()
        run, = self.session.runs
        link, = run.sources
        self.link = link.id
        self.folder = workspace.home / 'studio' / link.id
        self.video = workspace.home / 'videos' / 'Oval.avi'
        self.editor = f'/api/videos/{link.id}'
        self.open_editor = self.editor + '/editor'
        self.online = self.editor + '/results'
        self.saved = f'/api/activities/{self.session.id}/runs/{run.id}/sources/{link.id}/report'
        self.headers = {'X-RC-Session': self.session.id, 'X-RC-Run': run.id, 'X-RC-Source': link.id}
        with patch.dict(os.environ, RC_STUDIO_DATA=str(root)), \
                patch('src.web.api.RecordingStore', return_value=self.store):
            app = create_api(serve_frontend=False)
        self.client = self.enterContext(TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)))

    def read(self, url):
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200, response.text[:200])
        return response.json()['result'] if url == self.saved else response.json()

    def replace_bytes(self, name, old, new):
        path = self.folder / name
        stamp = path.stat()
        before = path.read_bytes()
        after = before.replace(old, new)
        self.assertNotEqual(before, after)
        self.assertEqual(len(before), len(after))
        path.write_bytes(after)
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(path.stat().st_mtime_ns, stamp.st_mtime_ns)

    def edit_headers(self):
        response = self.client.get(self.online, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        return {**self.headers, 'X-RC-Tracks': response.headers['X-RC-Tracks']}

    def recording(self):
        return self.store.recording('local', self.link)

    def republish(self, name='Amber'):
        """Another rerun commits the same samples as a new analysis."""
        tracks = json.loads(self.samples)
        tracks['video']['id'] = self.link
        tracks['cars'][0]['name'] = name
        return publish_tracks(self.store, 'local', self.link, tracks)

    def published(self):
        """The version editors pin and every samples file on disk, staged ones included."""
        files = sorted(self.folder.glob('tracks-*.json'))
        return self.recording().tracks_version(), [(path.name, path.read_bytes()) for path in files]

    def interrupted(self, action):
        """Run a peer's change once, inside the first measurement of the next read."""
        measure, done = result_service.analyse, []

        def analyse(*args, **kwargs):
            if not done:
                done.append(True)
                action()
            return measure(*args, **kwargs)

        return patch.object(result_service, 'analyse', side_effect=analyse)

    def test_old_editor_cannot_write_after_replacement_or_undo(self):
        old = self.edit_headers()
        # Another window republishes the exact same data, including car ID, box and name.
        self.republish()
        original = self.published()
        job = dict(frame=20, end_frame=389, bidirectional=False,
                   cars=[dict(id=7, name='Old', bbox=[101, 36, 14, 14])])
        actions = [
            ('PATCH', '/cars/7', dict(name='Stale')),
            ('POST', '/track', dict(job, keep_prefix=True)),
            ('POST', '/track', job),
            ('POST', '/track', dict(job, rf_detr=True)),
            ('POST', '/recover', dict(bidirectional=True, rf_detr=False)),
        ]
        with patch('src.web.services.tracking_jobs.TrackingJobs._execute') as worker:
            for headers in (old, {}, self.headers, {**self.headers, 'X-RC-Tracks': 'none'}):
                for method, suffix, body in actions:
                    reply = self.client.request(method, self.editor + suffix, headers=headers, json=body)
                    self.assertEqual(reply.status_code, 409, reply.text)
                    self.assertEqual(reply.headers['X-RC-Conflict'], 'tracks')
                    self.assertEqual(reply.json()['detail'], 'The saved tracks changed. Reopen this Run before editing.')
            worker.assert_not_called()
        self.assertEqual(self.published(), original)
        current = self.edit_headers()
        self.assertNotEqual(old, current)
        self.assertEqual(self.edit_headers(), current)
        rename = self.client.patch(self.editor + '/cars/7', headers=current, json={'name': 'Green'})
        self.assertEqual(rename.status_code, 200, rename.text)
        updated = self.edit_headers()
        self.assertNotEqual(updated, current)
        self.assertEqual(rename.headers['X-RC-Tracks'], updated['X-RC-Tracks'])
        # A rename is a display override. The samples stay as published.
        self.assertEqual(self.published()[1], original[1])
        self.republish('White')
        conflict = self.client.patch(self.editor + '/cars/7', headers=updated, json={'name': 'Stale'})
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(self.read(self.online)['cars'][0]['name'], 'White')

    def test_missing_result_is_a_precondition_not_permission_to_overwrite(self):
        self.open(measured=False)
        job = dict(frame=0, end_frame=50, bidirectional=False,
                   cars=[dict(id=7, name='New', bbox=[101, 36, 14, 14])])
        url = self.editor + '/track'
        self.assertEqual(self.client.post(url, headers=self.headers, json=job).status_code, 409)
        headers = {**self.setup_headers(), 'X-RC-Tracks': 'none'}
        with patch('src.web.services.tracking_jobs.TrackingJobs._execute') as worker:
            # A competing publication after a window opened an empty editor.
            self.republish()
            saved = self.published()
            reply = self.client.post(url, headers=headers, json=job)
            self.assertEqual(reply.status_code, 409)
            self.assertEqual(reply.headers['X-RC-Conflict'], 'tracks')
            worker.assert_not_called()
        self.assertEqual(self.published(), saved)

    def setup_headers(self):
        opened = self.client.get(self.editor, headers=self.headers).raise_for_status()
        return {**self.headers, 'X-RC-Setup': opened.headers['X-RC-Setup']}

    def assert_setup_conflict(self, response):
        self.assertEqual(response.status_code, 409, response.text[:200])
        self.assertEqual(response.headers['X-RC-Conflict'], 'setup')
        self.assertNotIn('cars', response.json())

    def change_job_calibration(self, **changes):
        opened = self.client.get(self.editor, headers=self.headers).raise_for_status()
        headers = {**self.headers, 'X-RC-Setup': opened.headers['X-RC-Setup']}
        body = dict(opened.json()['calibration'], **changes)
        return self.client.put(self.editor + '/calibration', headers=headers, json=body).raise_for_status()

    def draw_job_limits(self):
        # The manual rectangle is centred at (10, 15) metres.
        self.change_job_calibration(drive_mask=dict(outer=[[7, 13], [13, 13], [13, 17], [7, 17]]))

    def test_confirming_a_suggestion_checks_ownership_and_setup_without_opening_the_video(self):
        path = self.editor + '/setup'
        original = self.setup_headers()
        with patch('src.web.services.media.video_metadata', side_effect=AssertionError('decoded video')), \
                patch.object(ReportSource, 'tracks_version', side_effect=AssertionError('read tracks')):
            reply = self.client.head(path, headers=original)
            self.assertEqual(reply.status_code, 204)
            self.assertEqual(reply.content, b'')
            for key, value in original.items():
                self.assertEqual(reply.headers[key], value)
            wrong = {**original, 'X-RC-Run': 'wrong'}
            self.assertEqual(self.client.head(path, headers=wrong).status_code, 404)
        self.draw_job_limits()
        for headers in (original, self.headers):
            reply = self.client.head(path, headers=headers)
            self.assertEqual(reply.status_code, 409)
            self.assertEqual(reply.headers['X-RC-Conflict'], 'setup')
        self.assertEqual(self.client.head(path, headers=self.setup_headers()).status_code, 204)

    def scan(self, headers):
        with patch('src.web.routes.tracking.available', return_value=True):
            return self.client.post(self.editor + '/find?frame=10&end_frame=40', headers=headers)

    def test_scan_rejects_missing_stale_and_other_clip_setup_before_decoding(self):
        from src.web.services import media

        run, = self.session.runs
        workspace = ActivityWorkspace(self.store, 'local')
        updated, _ = workspace.attach(self.session.id, run.id, run.sources[0].asset_id, 5, 45, self.version)
        other = self.client.get('/api/videos/' + updated.runs[0].sources[-1].id).raise_for_status()
        foreign = {**self.headers, 'X-RC-Setup': other.headers['X-RC-Setup']}
        stale = self.setup_headers()
        self.draw_job_limits()
        for headers in ({}, self.headers, stale, foreign):
            with self.subTest(headers=headers), patch.object(media, 'read_frame', wraps=media.read_frame) as read, \
                    patch('src.web.routes.tracking.find_cars', return_value=dict(candidates=[])) as detect:
                response = self.scan(headers)
                self.assert_setup_conflict(response)
                self.assertNotIn('candidates', response.json())
                read.assert_not_called()
                detect.assert_not_called()

    def test_queued_scan_rechecks_setup_before_reading_the_first_frame(self):
        from src.web.services import media

        headers = self.setup_headers()
        executor = self.client.app.state.live.queue._executor
        submit = executor.submit
        waiting, resume = Event(), Event()

        def defer(work, *args, **kwargs):
            def run():
                waiting.set()
                self.assertTrue(resume.wait(10))
                return work(*args, **kwargs)
            return submit(run)

        with ThreadPoolExecutor(1) as pool, patch.object(executor, 'submit', defer), \
                patch('src.web.routes.tracking.find_cars', return_value=dict(candidates=[])) as detect, \
                patch.object(media, 'read_frame', wraps=media.read_frame) as read:
            pending = pool.submit(self.scan, headers)
            try:
                self.assertTrue(waiting.wait(5))
                self.draw_job_limits()
            finally:
                resume.set()
            self.assert_setup_conflict(pending.result(timeout=10))
            read.assert_not_called()
            detect.assert_not_called()

    def test_scan_discards_suggestions_after_peer_edit_and_releases_capture(self):
        self.draw_job_limits()
        headers = self.setup_headers()
        tracks = self.published()
        result = dict(candidates=[dict(bbox=[100, 32, 14, 14], score=0.94)])

        def detect(image, backgrounds, device, allowed):
            self.assertTrue(allowed((107, 39)))
            self.assertFalse(allowed((319, 179)))
            self.change_job_calibration(drive_mask=None)
            return result

        with patch('src.web.routes.tracking.find_cars', side_effect=detect):
            response = self.scan(headers)
        self.assert_setup_conflict(response)
        self.assertNotIn('candidates', response.json())
        queue = self.client.app.state.live.queue
        queue.reserve_capture()
        queue.release_capture()
        current = self.setup_headers()
        with patch('src.web.routes.tracking.find_cars', return_value=result) as fresh:
            response = self.scan(current).raise_for_status()
        self.assertIsNone(fresh.call_args.args[3])
        self.assertEqual(response.json(), result)
        for key, value in current.items():
            self.assertEqual(response.headers[key], value)
        self.assertEqual(self.published(), tracks)

    def test_jobs_require_the_displayed_setup_even_when_tracks_are_current(self):
        current = self.edit_headers()
        stale = {**current, **self.setup_headers()}
        self.draw_job_limits()
        self.assertEqual(self.edit_headers()['X-RC-Tracks'], current['X-RC-Tracks'])
        track = dict(frame=20, end_frame=389, cars=[dict(id=7, name='Amber', bbox=[101, 36, 14, 14])])
        with patch('src.web.services.tracking_jobs.TrackingJobs._execute') as worker:
            for suffix, body in (('/recover', dict(rf_detr=False)), ('/track', track),
                                 ('/track', dict(track, keep_prefix=True))):
                for headers in (stale, current):
                    reply = self.client.post(self.editor + suffix, headers=headers, json=body)
                    self.assert_setup_conflict(reply)
            worker.assert_not_called()
        self.assertEqual(self.read('/api/jobs'), [])

    def held_recovery(self):
        from concurrent.futures import Future
        from src.web.services.tracking_jobs import TrackingJobs

        # Hold the real HTTP job at worker entry, then replay it deterministically.
        pending = Future()

        def hold(queue, job, body):
            pending.set_result((queue, job, body))

        headers = {**self.edit_headers(), **self.setup_headers()}
        with patch.object(TrackingJobs, '_execute', hold):
            response = self.client.post(self.editor + '/recover', headers=headers, json=dict(rf_detr=False))
            job_id = response.raise_for_status().json()['id']
            queue, job, body = pending.result(timeout=5)
        self.assertEqual(self.read('/api/jobs/' + job_id)['status'], 'queued')

        def run():
            queue._execute(job, body)
            return self.read('/api/jobs/' + job_id)

        return run

    def assert_boundary_rejected(self, job, original):
        self.assertEqual(job['status'], 'error', job)
        self.assertEqual(job['conflict'], 'setup')
        self.assertIn('Calibration changed', job['message'])
        # The saved analysis is still current and the rejected one left no samples behind.
        self.assertEqual(self.published(), original)

    def test_queued_job_cannot_start_with_a_new_boundary(self):
        original = self.published()
        run = self.held_recovery()
        self.draw_job_limits()
        with patch('src.web.services.tracking_jobs.review_gaps') as review:
            job = run()
            self.assertEqual(review.call_count, 0)
        self.assert_boundary_rejected(job, original)

    def change_job_lens(self):
        lens = dict(K=[[160, 0, 160], [0, 160, 90], [0, 0, 1]], D=[0.5, 0, 0, 0, 0], width=320, height=180)
        save_setup(self.store, 'local', self.link, lens=lens)

    def test_temporary_lens_during_projection_does_not_move_the_admitted_boundary(self):
        self.draw_job_limits()
        run = self.held_recovery()

        @contextmanager
        def temporary_lens():
            self.change_job_lens()
            try:
                yield
            finally:
                save_setup(self.store, 'local', self.link, lens=None)

        with patch.object(self.store, 'projection_lock', temporary_lens()), \
                patch('src.web.services.tracking_jobs.review_gaps') as review:
            job = run()
        self.assertEqual(job['status'], 'done', job)
        # The temporary lens would map this point to x=13.107 m, outside the 13 m edge.
        self.assertTrue(review.call_args.kwargs['allowed']((308, 90), 0))

    def test_recovery_cannot_publish_after_limits_or_their_projection_change(self):
        original = self.published()

        def change_scale():
            # Keep the mask identical to isolate the projection from polygon edits.
            cal = self.recording().setup().calibration
            save_setup(self.store, 'local', self.link, calibration=cal.model_copy(update=dict(width=7)))

        for change in (lambda: self.change_job_calibration(drive_mask=None), change_scale, self.change_job_lens):
            with self.subTest(change=change):
                self.draw_job_limits()
                run = self.held_recovery()
                with patch('src.web.services.tracking_jobs.review_gaps', side_effect=lambda *a, **kw: change()):
                    job = run()
                self.assert_boundary_rejected(job, original)

    def test_finish_edit_during_recovery_keeps_the_boundary_and_the_new_line(self):
        self.draw_job_limits()
        run = self.held_recovery()
        line = [[160, 110], [160, 165]]

        def review(path, result, *args, allowed, **kwargs):
            self.assertTrue(allowed((110, 40), 0))
            self.assertFalse(allowed((319, 179), 0))
            self.change_job_calibration(finish=line, finish_reference=120)
            result['cars'][0]['name'] = 'Recovered'

        with patch('src.web.services.tracking_jobs.review_gaps', side_effect=review):
            job = run()
        self.assertEqual(job['status'], 'done', job)
        updated = self.read(self.online)
        self.assertEqual(updated['cars'][0]['name'], 'Recovered')
        self.assertEqual(updated['calibration']['finish'], line)
        self.assertAlmostEqual(updated['cars'][0]['laps'][0]['lap_time'], 8.375, places=3)

    def test_editor_snapshot_matches_both_reads_and_keeps_the_report_bytes(self):
        metadata = self.client.get(self.editor, headers=self.headers).raise_for_status()
        report = self.client.get(self.online, headers=self.headers).raise_for_status()
        with patch.object(self.store, 'listing', wraps=self.store.listing) as listing:
            opened = self.client.get(self.open_editor, headers=self.headers).raise_for_status()
        listing.assert_called_once()
        self.assertEqual(opened.json(), dict(video=metadata.json(), result=report.json()))
        self.assertIn(report.content, opened.content)
        self.assertEqual(opened.headers['Cache-Control'], 'no-store')
        for key, value in self.headers.items():
            self.assertEqual(opened.headers[key], value)
        self.assertEqual(opened.headers['X-RC-Setup'], metadata.headers['X-RC-Setup'])
        self.assertEqual(opened.headers['X-RC-Tracks'], report.headers['X-RC-Tracks'])

    def test_untracked_editor_does_not_read_results_or_allow_unbound_requests(self):
        self.open(measured=False)
        with patch.object(result_service.ResultService, 'read', side_effect=AssertionError('read missing tracks')):
            opened = self.client.get(self.open_editor, headers=self.headers).raise_for_status()
            metadata = self.client.get(self.editor, headers=self.headers).raise_for_status()
            self.assertFalse(opened.json()['video']['tracked'])
            self.assertEqual(opened.json(), dict(video=metadata.json(), result=None))
            self.assertEqual(opened.headers['Cache-Control'], 'no-store')
            self.assertEqual(opened.headers['X-RC-Setup'], metadata.headers['X-RC-Setup'])
            self.assertEqual(opened.headers['X-RC-Tracks'], 'none')
            self.assertEqual(self.client.get(self.open_editor).status_code, 404)
            for key in self.headers:
                incomplete = self.headers.copy()
                incomplete.pop(key)
                for headers in (incomplete, {**self.headers, key: 'wrong'}):
                    self.assertEqual(self.client.get(self.open_editor, headers=headers).status_code, 404)
            self.video.unlink()
            missing = self.client.get(self.open_editor, headers=self.headers)
            self.assertEqual(missing.status_code, 404)
            self.assertEqual(missing.headers['Cache-Control'], 'no-store')

    def test_editor_rejects_peer_setup_change_after_metadata_before_warm_read(self):
        first = self.client.get(self.open_editor, headers=self.headers).raise_for_status()
        self.assertTrue(first.json()['result']['cars'][0]['laps'])
        read = result_service.ResultService.read

        def change_finish(service, *args, **kwargs):
            self.assertFalse(self.store.lock.locked())
            self.change_job_calibration(finish=[])
            return read(service, *args, **kwargs)

        with patch.object(result_service.ResultService, 'read', change_finish):
            stale = self.client.get(self.open_editor, headers=self.headers)
        self.assert_setup_conflict(stale)
        self.assertEqual(stale.headers['Cache-Control'], 'no-store')
        fresh = self.client.get(self.open_editor, headers=self.headers).raise_for_status()
        self.assertNotEqual(first.headers['X-RC-Setup'], fresh.headers['X-RC-Setup'])
        self.assertEqual(fresh.json()['video']['calibration']['finish'], [])
        # Without a line from the driver the report times the laps from the default line.
        self.assertFalse(first.json()['result']['finish']['default'])
        self.assertTrue(fresh.json()['result']['finish']['default'])

    def test_peer_finish_change_between_metadata_and_report_rejects_every_stale_read(self):
        previous = self.setup_headers()
        before = self.client.get(self.online, headers=previous).raise_for_status()
        body = dict(before.json()['calibration'], finish=[])
        # A finish edit keeps the camera fit. The saved geometry re-times the laps without the video.
        with patch.object(result_service, '_plane', side_effect=AssertionError('decoded video')):
            saved = self.client.put(self.editor + '/calibration', headers=previous, json=body).raise_for_status()
        self.assertTrue(self.recording().snapshot().published)
        current = self.setup_headers()
        self.assertEqual(current['X-RC-Setup'], saved.headers['X-RC-Setup'])
        with patch.object(result_service, 'analyse', wraps=result_service.analyse) as measure:
            self.assert_setup_conflict(self.client.get(self.online, headers=previous))
            measure.assert_not_called()
            fresh = self.client.get(self.online, headers=current).raise_for_status()
            self.assertEqual(fresh.headers['X-RC-Setup'], current['X-RC-Setup'])
            self.assertEqual(fresh.headers['X-RC-Tracks'], before.headers['X-RC-Tracks'])
            self.assertEqual(fresh.json()['calibration']['finish'], [])
            self.assertFalse(before.json()['finish']['default'])
            self.assertTrue(fresh.json()['finish']['default'])
            measure.reset_mock()
            self.assert_setup_conflict(self.client.get(self.online, headers=previous))
            measure.assert_not_called()
            again = self.client.get(self.online, headers=current).raise_for_status()
            self.assertEqual(again.content, fresh.content)
            self.assertEqual(again.headers['X-RC-Setup'], current['X-RC-Setup'])

    def test_finish_change_during_measurement_cannot_publish_a_mixed_report(self):
        previous = self.setup_headers()

        def change_finish():
            cal = self.recording().setup().calibration
            save_setup(self.store, 'local', self.link, calibration=cal.model_copy(update=dict(finish=[])))

        with self.interrupted(change_finish):
            self.assert_setup_conflict(self.client.get(self.online, headers=previous))
        fresh = self.client.get(self.online, headers=self.setup_headers()).raise_for_status()
        self.assertEqual(fresh.json()['calibration']['finish'], [])
        self.assertTrue(fresh.json()['finish']['default'])
        self.video.unlink()
        self.assertTrue(self.read(self.saved)['finish']['default'])
        self.assertEqual(self.read(self.saved)['cars'][0]['laps'], fresh.json()['cars'][0]['laps'])

    def test_waiting_reader_cannot_replace_newer_offline_geometry(self):
        original = self.client.get(self.editor).raise_for_status()
        headers = {**self.headers, 'X-RC-Setup': original.headers['X-RC-Setup']}
        queued, resume = Event(), Event()
        lock = self.store.projection_lock

        @contextmanager
        def wait_for_newer_camera():
            queued.set()
            self.assertTrue(resume.wait(15))
            with lock:
                yield

        with ThreadPoolExecutor(1) as pool:
            try:
                with patch.object(self.store, 'projection_lock', wait_for_newer_camera()):
                    first = pool.submit(self.client.get, self.online, headers=headers)
                    self.assertTrue(queued.wait(5))
                updated = dict(original.json()['calibration'], width=7)
                self.client.put(self.editor + '/calibration', headers=headers, json=updated).raise_for_status()
                self.assertEqual(self.read(self.online)['calibration']['width'], 7)
                archive = self.folder / 'report-motion.npz'
                prepared = archive.read_bytes()
            finally:
                resume.set()
            self.assert_setup_conflict(first.result(timeout=10))
        self.assertTrue(archive.read_bytes() == prepared, 'An older reader replaced current camera geometry')
        self.video.unlink()
        self.assertEqual(self.read(self.saved)['calibration']['width'], 7)

    def test_timing_change_during_serialization_rejects_the_stale_report(self):
        save_setup(self.store, 'local', self.link, calibration=None, timing=dict(finish=[[160, 10], [160, 60]]))
        previous = self.setup_headers()
        render = JSONResponse.render

        def replace_line(response, content):
            body = render(response, content)
            if 'cars' in content:
                save_setup(self.store, 'local', self.link, timing=dict(finish=[[300, 10], [300, 60]]))
            return body

        with patch.object(JSONResponse, 'render', replace_line):
            self.assert_setup_conflict(self.client.get(self.online, headers=previous))
        self.assertEqual(self.read(self.online)['cars'][0]['laps'], [])

    def test_editor_rejects_a_report_changed_during_measurement(self):
        with self.interrupted(lambda: self.republish('Green')):
            response = self.client.get(self.online, headers=self.headers)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.headers['X-RC-Conflict'], 'tracks')
        self.assertEqual(self.read(self.online)['cars'][0]['name'], 'Green')

    def test_delayed_job_cannot_consume_or_publish_another_generation(self):
        from src.web.schemas import AnalysisOptions
        from src.web.services.tracking_jobs import TrackingJobs

        recording = self.store.recording('local', self.headers['X-RC-Source'])
        queue = TrackingJobs(self.store)
        self.addCleanup(queue.shutdown)
        options = AnalysisOptions(rf_detr=False)

        def replace(*args, **kwargs):
            self.republish('Green')

        for queued in (True, False):
            with self.subTest(queued=queued), patch.object(queue, 'tracking_guard', return_value=None), \
                    patch('src.web.services.tracking_jobs.review_gaps', side_effect=replace) as review:
                # Hold the executor so another publisher can replace the tracks after admission.
                with patch.object(queue._executor, 'submit') as submit:
                    job = queue.enqueue(recording, options, setup=recording.setup().version)
                if queued:
                    replace()
                run, pending, body = submit.call_args.args
                run(pending, body)
                self.assertEqual(review.call_count, int(not queued))
                finished = queue.status(recording.owner, job['id'])
                self.assertEqual(finished['status'], 'error', finished)
                self.assertIn('saved tracks changed', finished['message'])
                self.assertEqual(finished['conflict'], 'tracks')
                self.assertEqual(self.read(self.online)['cars'][0]['name'], 'Green')
                # Only the other generation is on disk. The stale job left no samples behind.
                self.assertEqual([name for name, _ in self.published()[1]],
                                 [recording.tracks_file(recording.analysis().id).name])
                self.republish()

    def test_repeated_reads_match_and_keep_request_headers_separate(self):
        for calibrated in (True, False):
            if not calibrated:
                save_setup(self.store, 'local', self.link, calibration=None)
            for url in (self.online, self.saved):
                with self.subTest(calibrated=calibrated, url=url):
                    first = self.client.get(url)
                    self.assertEqual(first.status_code, 200)
                    self.assertNotIn('X-RC-Run', first.headers)
                    headers = self.headers if url == self.online else {}
                    with patch.object(result_service, '_plane', wraps=result_service._plane) as align:
                        second = self.client.get(url, headers=headers)
                    self.assertEqual(second.status_code, 200)
                    self.assertEqual(second.content, first.content)
                    for name, value in headers.items():
                        self.assertEqual(second.headers.get(name), value)
                    # Only the editor preview aligns frames. The saved geometry answers the Run report.
                    self.assertEqual(align.call_count, int(calibrated and url == self.online))

    def test_temporary_windows_sharing_conflict_retries_only_the_rename(self):
        path = self.folder / 'marks.json'
        self.store.atomic_json(path, dict(lap=1))
        original = path.read_bytes()
        replace = Path.replace
        blocked = PermissionError('Temporary sharing conflict')
        blocked.winerror = 5
        attempts = []

        def commit(staged, target):
            self.assertEqual(path.read_bytes(), original)
            attempts.append(staged.read_bytes())
            if len(attempts) == 1:
                raise blocked
            return replace(staged, target)

        with patch.object(Path, 'replace', commit):
            self.store.atomic_json(path, dict(lap=2))
        self.assertEqual(attempts, [path.read_bytes()] * 2)
        self.assertNotEqual(path.read_bytes(), original)
        with patch.object(Path, 'replace', side_effect=blocked) as denied:
            with self.assertRaises(PermissionError):
                self.store.atomic_json(path, {})
        self.assertEqual(denied.call_count, 4)
        self.assertEqual(path.read_bytes(), attempts[-1])

    def test_rename_and_rerun_are_visible_in_both_views(self):
        for url in (self.online, self.saved):
            self.assertEqual(self.read(url)['cars'][0]['name'], 'Amber')
        samples = self.published()[1]
        renamed = self.client.patch(self.editor + '/cars/7', json={'name': 'Green'}, headers=self.edit_headers())
        self.assertEqual(renamed.status_code, 200)
        for url in (self.online, self.saved):
            self.assertEqual(self.read(url)['cars'][0]['name'], 'Green')
        self.assertEqual(self.published()[1], samples)
        self.republish('White')
        for url in (self.online, self.saved):
            self.assertEqual(self.read(url)['cars'][0]['name'], 'White')

    def test_finish_line_edit_changes_laps_in_both_views(self):
        save_setup(self.store, 'local', self.link, calibration=None, timing=dict(finish=[[160, 10], [160, 60]]))
        for url in (self.online, self.saved):
            self.assertEqual(len(self.read(url)['cars'][0]['laps']), 2)
        save_setup(self.store, 'local', self.link, timing=dict(finish=[[300, 10], [300, 60]]))
        for url in (self.online, self.saved):
            self.assertEqual(self.read(url)['cars'][0]['laps'], [])

    def test_edit_during_measurement_cannot_poison_the_next_read(self):
        with self.interrupted(lambda: self.republish('Green')) as measure:
            response = self.client.get(self.online)
        self.assertTrue(measure.called)
        self.assertIn(response.status_code, (200, 409))
        self.assertEqual(self.read(self.online)['cars'][0]['name'], 'Green')

    def test_rename_then_undo_cannot_pin_the_temporary_name(self):
        version, original = self.published()
        read = ReportSource.read_tracks

        def rename(name):
            headers = {**self.headers, 'X-RC-Tracks': self.recording().tracks_version()}
            self.client.patch(self.editor + '/cars/7', headers=headers, json={'name': name}).raise_for_status()

        def temporary_rename(source, *args, **kwargs):
            rename('Green')
            try:
                return read(source, *args, **kwargs)
            finally:
                rename('Amber')

        with patch.object(ReportSource, 'read_tracks', autospec=True, side_effect=temporary_rename) as load:
            response = self.client.get(self.online)
        self.assertTrue(load.called)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.headers['X-RC-Conflict'], 'tracks')
        # The undo restores the name, not the version an editor may have pinned.
        self.assertEqual(self.published(), (f'{version}:2', original))
        self.assertEqual(self.read(self.online)['cars'][0]['name'], 'Amber')

    def test_new_calibration_requires_new_geometry_and_changes_distance(self):
        original = self.read(self.online)['cars'][0]['stats']['measured_distance']
        self.assertEqual(self.read(self.saved)['calibration']['width'], 6)
        cal = self.recording().setup().calibration
        save_setup(self.store, 'local', self.link, calibration=cal.model_copy(update=dict(width=7)))
        self.assertEqual(self.client.get(self.saved).status_code, 409)
        # The laps wait for the video to supply the new geometry.
        self.assertFalse(self.recording().snapshot().published)
        for url in (self.online, self.saved):
            result = self.read(url)
            self.assertEqual(result['calibration']['width'], 7)
            self.assertGreater(result['cars'][0]['stats']['measured_distance'], original)
        self.assertTrue(self.recording().snapshot().published)

    def test_warm_online_read_repairs_missing_preview_and_damaged_saved_geometry(self):
        self.read(self.online)
        self.read(self.saved)
        self.replace_bytes('report-motion.npz', b'PK', b'XX')
        self.assertEqual(self.client.get(self.saved).status_code, 409)
        image = self.read(self.online)['bird']['image']
        self.read(self.saved)
        (self.folder / ('bird-' + image.rsplit('/', 1)[1])).unlink()
        self.assertEqual(self.client.get(image).status_code, 404)
        repaired = self.read(self.online)['bird']['image']
        self.assertEqual(self.client.get(repaired).status_code, 200)

    def test_temporary_render_failure_does_not_hide_a_later_preview(self):
        with patch.object(TrackPlane, 'render', side_effect=OSError('Disk temporarily full')):
            first = self.read(self.online)
        self.assertIn('bird_error', first)
        self.assertNotIn('bird', first)
        result = self.read(self.online)
        self.assertNotIn('bird_error', result)
        self.assertIn('bird', result)

    def test_broken_calibration_is_rejected_until_repaired(self):
        def replace(document):
            with self.recording().catalogue.transaction(write=True) as db:
                saved, = db.execute('SELECT calibration FROM setup WHERE source=?', (self.link,)).fetchone()
                db.execute('UPDATE setup SET calibration=? WHERE source=?', (document, self.link))
            return saved

        for url in (self.online, self.saved):
            self.read(url)
        original = replace('{')
        for url in (self.saved, self.online):
            self.assertEqual(self.client.get(url).status_code, 409)
        # A failed read does not repair or discard the damaged document.
        self.assertEqual(replace(original), '{')
        for url in (self.online, self.saved):
            self.assertEqual(len(self.read(url)['cars'][0]['laps']), 2)

    def test_warm_read_rebuilds_a_truncated_alignment_archive(self):
        first = self.read(self.online)
        path = self.folder / 'alignment.npz'
        path.write_bytes(b'PK\x03\x04')
        result = self.read(self.online)
        self.assertGreater(path.stat().st_size, 4)
        self.assertEqual(result['cars'], first['cars'])
        self.assertEqual(self.client.get(result['bird']['image']).status_code, 200)

    def test_reopen_repairs_geometry_replaced_during_serialization(self):
        render = JSONResponse.render

        def damage_after_projection(response, content):
            body = render(response, content)
            (self.folder / 'report-motion.npz').write_bytes(b'damaged')
            return body

        with patch.object(JSONResponse, 'render', damage_after_projection):
            self.read(self.online)
        self.assertEqual(self.client.get(self.saved).status_code, 409)
        self.read(self.online)
        self.assertEqual(len(self.read(self.saved)['cars'][0]['laps']), 2)

    def test_warm_reads_still_check_run_and_media_ownership(self):
        self.read(self.online)
        self.read(self.saved)
        wrong = {**self.headers, 'X-RC-Run': '0' * 24}
        self.assertEqual(self.client.get(self.online, headers=wrong).status_code, 404)
        entry, _ = self.catalogue.move_to_trash(self.session, self.version, 0)
        for url in (self.online, self.saved):
            self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.get(self.open_editor, headers=self.headers).status_code, 404)
        self.catalogue.restore(entry)
        self.read(self.online)
        self.client.get(self.open_editor, headers=self.headers).raise_for_status()
        self.video.unlink()
        self.assertEqual(self.client.get(self.open_editor, headers=self.headers).status_code, 404)
        self.assertEqual(self.client.get(self.online).status_code, 404)
        self.assertEqual(len(self.read(self.saved)['cars'][0]['laps']), 2)
