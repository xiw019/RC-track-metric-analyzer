"""A warm report must honor the same evidence and ownership checks as a cold read."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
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


class ReportReopenTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        measured_run(root, *seed(root))
        self.store = RecordingStore(root)
        workspace = ActivityWorkspace(self.store, 'local')
        self.catalogue = workspace.catalogue
        (self.session, self.version), = self.catalogue.activities()
        run, = self.session.runs
        link, = run.sources
        self.folder = workspace.home / 'studio' / link.id
        self.video = workspace.home / 'videos' / 'Oval.avi'
        self.editor = f'/api/videos/{link.id}'
        self.open_editor = self.editor + '/editor'
        self.online = self.editor + '/results'
        self.saved = f'/api/activities/{self.session.id}/runs/{run.id}/sources/{link.id}/report'
        self.headers = {'X-RC-Session': self.session.id, 'X-RC-Run': run.id, 'X-RC-Source': link.id}
        with patch.dict(os.environ, RC_STUDIO_DATA=str(root)), \
                patch('src.web.api.RecordingStore', return_value=self.store):
            app = create_api(desktop=True, serve_frontend=False)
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

    def test_old_editor_cannot_write_after_replacement_or_undo(self):
        old = self.edit_headers()
        path = self.folder / 'tracks.json'
        original = path.read_bytes()
        # Another window republishes the exact same data, including car ID, box and name.
        self.store.atomic_json(path, json.loads(original))
        self.assertEqual(path.read_bytes(), original)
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
        self.assertEqual(path.read_bytes(), original)
        current = self.edit_headers()
        self.assertNotEqual(old, current)
        self.assertEqual(self.edit_headers(), current)
        rename = self.client.patch(self.editor + '/cars/7', headers=current, json={'name': 'Green'})
        self.assertEqual(rename.status_code, 200, rename.text)
        updated = self.edit_headers()
        self.assertNotEqual(updated, current)
        self.assertEqual(rename.headers['X-RC-Tracks'], updated['X-RC-Tracks'])
        self.assertEqual(path.read_bytes(), original)
        self.replace_bytes('tracks.json', b'Amber', b'White')
        conflict = self.client.patch(self.editor + '/cars/7', headers=updated, json={'name': 'Stale'})
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(self.read(self.online)['cars'][0]['name'], 'White')

    def test_missing_result_is_a_precondition_not_permission_to_overwrite(self):
        path = self.folder / 'tracks.json'
        saved = path.read_bytes()
        path.unlink()
        job = dict(frame=0, end_frame=50, bidirectional=False,
                   cars=[dict(id=7, name='New', bbox=[101, 36, 14, 14])])
        url = self.editor + '/track'
        self.assertEqual(self.client.post(url, headers=self.headers, json=job).status_code, 409)
        headers = {**self.headers, 'X-RC-Tracks': 'none'}
        with patch('src.web.services.tracking_jobs.TrackingJobs._execute') as worker:
            # A competing publication after a window opened an empty editor.
            path.write_bytes(saved)
            self.assertEqual(self.client.post(url, headers=headers, json=job).status_code, 409)
            worker.assert_not_called()
        self.assertEqual(path.read_bytes(), saved)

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
        tracks = (self.folder / 'tracks.json').read_bytes()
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
        self.assertTrue((self.folder / 'tracks.json').read_bytes() == tracks)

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
        self.assertTrue((self.folder / 'tracks.json').read_bytes() == original)
        self.assertFalse((self.folder / 'previous.json').exists())

    def test_queued_job_cannot_start_with_a_new_boundary(self):
        original = (self.folder / 'tracks.json').read_bytes()
        run = self.held_recovery()
        self.draw_job_limits()
        with patch('src.web.services.tracking_jobs.review_gaps') as review:
            job = run()
            self.assertEqual(review.call_count, 0)
        self.assert_boundary_rejected(job, original)

    def change_job_lens(self):
        lens = dict(K=[[160, 0, 160], [0, 160, 90], [0, 0, 1]], D=[0.5, 0, 0, 0, 0], width=320, height=180)
        self.store.atomic_json(self.folder / 'lens.json', lens)

    def test_temporary_lens_during_projection_does_not_move_the_admitted_boundary(self):
        self.draw_job_limits()
        run = self.held_recovery()

        @contextmanager
        def temporary_lens():
            self.change_job_lens()
            try:
                yield
            finally:
                (self.folder / 'lens.json').unlink()

        with patch.object(self.store, 'projection_lock', temporary_lens()), \
                patch('src.web.services.tracking_jobs.review_gaps') as review:
            job = run()
        self.assertEqual(job['status'], 'done', job)
        # The temporary lens would map this point to x=13.107 m, outside the 13 m edge.
        self.assertTrue(review.call_args.kwargs['allowed']((308, 90), 0))

    def test_recovery_cannot_publish_after_limits_or_their_projection_change(self):
        original = (self.folder / 'tracks.json').read_bytes()
        path = self.folder / 'calibration.json'

        def change_scale():
            # Keep the mask identical to isolate the projection from polygon edits.
            self.store.atomic_json(path, dict(json.loads(path.read_bytes()), width=7))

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

    def test_editor_snapshot_matches_both_reads_and_keeps_the_cached_report_bytes(self):
        metadata = self.client.get(self.editor, headers=self.headers).raise_for_status()
        report = self.client.get(self.online, headers=self.headers).raise_for_status()
        with patch.object(result_service, 'analyse', side_effect=AssertionError('recomputed report')), \
                patch.object(self.store, 'listing', wraps=self.store.listing) as listing:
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
        (self.folder / 'tracks.json').unlink()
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
        self.assertEqual(fresh.json()['result']['cars'][0]['laps'], [])

    def test_peer_finish_change_between_metadata_and_report_rejects_even_a_warm_hit(self):
        previous = self.setup_headers()
        before = self.client.get(self.online, headers=previous).raise_for_status()
        body = dict(before.json()['calibration'], finish=[])
        saved = self.client.put(self.editor + '/calibration', headers=previous, json=body).raise_for_status()
        current = self.setup_headers()
        self.assertEqual(current['X-RC-Setup'], saved.headers['X-RC-Setup'])
        with patch.object(result_service, 'analyse', wraps=result_service.analyse) as measure:
            self.assert_setup_conflict(self.client.get(self.online, headers=previous))
            measure.assert_not_called()
            fresh = self.client.get(self.online, headers=current).raise_for_status()
            self.assertEqual(fresh.headers['X-RC-Setup'], current['X-RC-Setup'])
            self.assertEqual(fresh.headers['X-RC-Tracks'], before.headers['X-RC-Tracks'])
            self.assertEqual(fresh.json()['calibration']['finish'], [])
            self.assertEqual(fresh.json()['cars'][0]['laps'], [])
            measure.reset_mock()
            self.assert_setup_conflict(self.client.get(self.online, headers=previous))
            cached = self.client.get(self.online, headers=current).raise_for_status()
            self.assertEqual(cached.content, fresh.content)
            self.assertEqual(cached.headers['X-RC-Setup'], current['X-RC-Setup'])
            measure.assert_not_called()

    def test_finish_change_during_cold_measurement_cannot_publish_a_mixed_report(self):
        previous = self.setup_headers()
        path = self.folder / 'calibration.json'
        measure = result_service.analyse

        def change_finish(*args, **kwargs):
            self.store.atomic_json(path, dict(json.loads(path.read_bytes()), finish=[]))
            return measure(*args, **kwargs)

        with patch.object(result_service, 'analyse', side_effect=change_finish):
            self.assert_setup_conflict(self.client.get(self.online, headers=previous))
        fresh = self.client.get(self.online, headers=self.setup_headers()).raise_for_status()
        self.assertEqual(fresh.json()['calibration']['finish'], [])
        self.assertEqual(fresh.json()['cars'][0]['laps'], [])
        self.video.unlink()
        self.assertEqual(self.read(self.saved)['cars'][0]['laps'], [])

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

    def test_timing_change_during_serialization_rejects_same_stamp_edit(self):
        (self.folder / 'calibration.json').unlink()
        self.store.atomic_json(self.folder / 'timing.json', dict(finish=[[160, 10], [160, 60]]))
        previous = self.setup_headers()
        render = JSONResponse.render

        def replace_line(response, content):
            body = render(response, content)
            if 'cars' in content:
                self.replace_bytes('timing.json', b'160', b'300')
            return body

        with patch.object(JSONResponse, 'render', replace_line):
            self.assert_setup_conflict(self.client.get(self.online, headers=previous))
        self.assertEqual(self.read(self.online)['cars'][0]['laps'], [])

    def test_editor_rejects_a_report_changed_during_measurement(self):
        measure = result_service.analyse

        def replace(*args, **kwargs):
            self.replace_bytes('tracks.json', b'Amber', b'Green')
            return measure(*args, **kwargs)

        with patch.object(result_service, 'analyse', side_effect=replace):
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
            self.replace_bytes('tracks.json', b'Amber', b'Green')

        for queued in (True, False):
            with self.subTest(queued=queued), patch.object(queue, 'tracking_guard', return_value=None), \
                    patch('src.web.services.tracking_jobs.review_gaps', side_effect=replace) as review:
                # Hold the executor so another publisher can replace the tracks after admission.
                with patch.object(queue._executor, 'submit') as submit:
                    job = queue.enqueue(recording, options, setup=recording.setup_version())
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
                self.assertFalse((self.folder / 'previous.json').exists())
                self.replace_bytes('tracks.json', b'Green', b'Amber')

    def test_unchanged_reads_skip_measurement_and_keep_request_headers_separate(self):
        for calibrated in (True, False):
            if not calibrated:
                (self.folder / 'calibration.json').unlink()
            for url in (self.online, self.saved):
                with self.subTest(calibrated=calibrated, url=url):
                    with patch.object(result_service, 'analyse', wraps=result_service.analyse) as cold:
                        first = self.client.get(url)
                    self.assertEqual(first.status_code, 200)
                    if url == self.online:
                        self.assertEqual(cold.call_count, 1)
                    self.assertNotIn('X-RC-Run', first.headers)
                    headers = self.headers if url == self.online else {}
                    with patch.object(result_service, 'analyse', wraps=result_service.analyse) as analyse:
                        second = self.client.get(url, headers=headers)
                    self.assertEqual(second.status_code, 200)
                    self.assertEqual(second.content, first.content)
                    for name, value in headers.items():
                        self.assertEqual(second.headers.get(name), value)
                    self.assertEqual(analyse.call_count, 0)

    def test_report_file_handles_do_not_block_windows_publication_during_measurement(self):
        opened, measured = [], []
        original, analyse = Path.open, result_service.analyse

        def watch(path, *args, **kwargs):
            if path == self.folder / 'tracks.json':
                opened.append(self.store.lock.locked())
            return original(path, *args, **kwargs)

        def measure(*args, **kwargs):
            measured.append(self.store.lock.locked())
            return analyse(*args, **kwargs)

        with patch.object(Path, 'open', watch), patch.object(result_service, 'analyse', measure):
            for url in (self.online, self.saved):
                self.read(url)
                self.read(url)
        self.assertTrue(opened and all(opened))
        self.assertEqual(measured, [False, False])

    def test_temporary_windows_sharing_conflict_retries_only_the_rename(self):
        path = self.folder / 'tracks.json'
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

        headers = self.edit_headers()
        with patch.object(Path, 'replace', commit):
            rename = self.client.patch(self.editor + '/cars/7', headers=headers, json={'name': 'Blue'})
            self.assertEqual(rename.status_code, 200)
        aliases, = self.folder.glob('names-*.json')
        self.assertEqual(attempts, [aliases.read_bytes()] * 2)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(self.read(self.online)['cars'][0]['name'], 'Blue')
        with patch.object(Path, 'replace', side_effect=blocked) as denied:
            with self.assertRaises(PermissionError):
                self.store.atomic_json(aliases, {})
        self.assertEqual(denied.call_count, 4)
        self.assertEqual(aliases.read_bytes(), attempts[-1])

    def test_rename_and_same_stamp_track_edit_are_visible_in_both_views(self):
        for url in (self.online, self.saved):
            self.assertEqual(self.read(url)['cars'][0]['name'], 'Amber')
        renamed = self.client.patch(self.editor + '/cars/7', json={'name': 'Green'}, headers=self.edit_headers())
        self.assertEqual(renamed.status_code, 200)
        for url in (self.online, self.saved):
            self.assertEqual(self.read(url)['cars'][0]['name'], 'Green')
        self.replace_bytes('tracks.json', b'Amber', b'White')
        for url in (self.online, self.saved):
            self.assertEqual(self.read(url)['cars'][0]['name'], 'White')

    def test_finish_line_edit_changes_laps_without_changing_file_stamp(self):
        (self.folder / 'calibration.json').unlink()
        timing = self.folder / 'timing.json'
        RecordingStore.atomic_json(timing, dict(finish=[[160, 10], [160, 60]]))
        for url in (self.online, self.saved):
            self.assertEqual(len(self.read(url)['cars'][0]['laps']), 2)
        self.replace_bytes('timing.json', b'160', b'300')
        for url in (self.online, self.saved):
            self.assertEqual(self.read(url)['cars'][0]['laps'], [])

    def test_edit_during_measurement_cannot_poison_the_next_read(self):
        measure = result_service.analyse
        edited = False

        def rename_while_measuring(*args, **kwargs):
            nonlocal edited
            if not edited:
                self.replace_bytes('tracks.json', b'Amber', b'Green')
                edited = True
            return measure(*args, **kwargs)

        with patch.object(result_service, 'analyse', side_effect=rename_while_measuring):
            response = self.client.get(self.online)
        self.assertTrue(edited)
        self.assertIn(response.status_code, (200, 409))
        self.assertEqual(self.read(self.online)['cars'][0]['name'], 'Green')

    def test_atomic_edit_then_undo_cannot_pin_the_temporary_name(self):
        path = self.folder / 'tracks.json'
        original = path.read_bytes()
        tracks = json.loads(original)
        read = ReportSource.read_tracks

        def temporary_rename(source, *args, **kwargs):
            tracks['cars'][0]['name'] = 'Green'
            RecordingStore.atomic_json(path, tracks)
            try:
                return read(source, *args, **kwargs)
            finally:
                tracks['cars'][0]['name'] = 'Amber'
                RecordingStore.atomic_json(path, tracks)

        with patch.object(ReportSource, 'read_tracks', autospec=True, side_effect=temporary_rename) as load:
            response = self.client.get(self.online)
        self.assertTrue(load.called)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.headers['X-RC-Conflict'], 'tracks')
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(self.read(self.online)['cars'][0]['name'], 'Amber')

    def test_new_calibration_requires_new_geometry_and_changes_distance(self):
        original = self.read(self.online)['cars'][0]['stats']['measured_distance']
        self.assertEqual(self.read(self.saved)['calibration']['width'], 6)
        self.replace_bytes('calibration.json', b'"width": 6', b'"width": 7')
        self.assertEqual(self.client.get(self.saved).status_code, 409)
        for url in (self.online, self.saved):
            result = self.read(url)
            self.assertEqual(result['calibration']['width'], 7)
            self.assertGreater(result['cars'][0]['stats']['measured_distance'], original)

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
        path = self.folder / 'calibration.json'
        original = path.read_bytes()
        for url in (self.online, self.saved):
            self.read(url)
        path.write_bytes(b'{')
        for url in (self.saved, self.online):
            self.assertEqual(self.client.get(url).status_code, 409)
        self.assertEqual(path.read_bytes(), b'{')
        path.write_bytes(original)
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
