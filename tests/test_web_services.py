"""Boundary checks for the recording store and tracking worker."""

from datetime import date
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.domain.activity import ActivitySession, Run
from src.web.routes.tracking import register_tracking
from src.web.schemas import AnalysisOptions
from src.web.services.activity_catalogue import CatalogueUnavailable
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.recording_store import RecordingStore
from src.web.services.result_service import Measured
from run_fixture import publish_tracks, stub_link
from src.web.services.tracking_jobs import TrackingJobs
from src.core.tracking_samples import append_samples


class ServiceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = RecordingStore(Path(temporary.name))

    def saved(self, owner, link):
        """The published generation and every samples file on disk."""
        recording = self.store.recording(owner, link)
        return recording.tracks_version(), {p.name: p.read_bytes() for p in recording.folder.glob('tracks-*')}

    def test_linked_names_select_only_exact_media_entries(self):
        folder = self.store.videos_dir('driver')
        camera = folder / 'Camera.MP4'
        camera.touch()
        (folder / 'unrelated.avi').touch()
        (folder / 'notes.txt').touch()
        (folder / 'directory.mp4').mkdir()
        (folder.parent / 'outside.mp4').touch()
        names = {'camera.MP4', 'notes.txt', 'directory.mp4', '../outside.mp4'}
        self.assertEqual(self.store.listing('driver', names=names), {})
        key = self.store.asset_id(camera.name)
        with patch.object(self.store, 'asset_id', wraps=self.store.asset_id) as identify:
            self.assertEqual(self.store.listing('driver', names=names | {camera.name}), {key: camera})
            identify.assert_called_once_with(camera.name)
        self.assertEqual(len(self.store.listing('driver')), 2)

    @unittest.skipUnless(os.name == 'nt', 'Windows resolves the old spelling after a case-only rename')
    def test_case_change_during_metadata_read_invalidates_link(self):
        path = self.store.videos_dir('driver') / 'Camera.avi'
        path.touch()
        workspace = ActivityWorkspace(self.store, 'driver')
        with patch('src.web.services.media.video_metadata', return_value={'frames': 10}):
            session, _ = workspace.import_session('Practice', date.today(), self.store.asset_id(path.name))
        link = session.runs[0].sources[0].id

        def rename(video):
            video.rename(video.with_name('temp.avi')).rename(video.with_name('camera.avi'))
            return {'frames': 10}

        with patch('src.web.services.media.video_metadata', rename), self.assertRaises(HTTPException) as denied:
            self.store.recording('driver', link).analysis_source()
        self.assertEqual(denied.exception.status_code, 404)

    def test_invalid_replacement_preserves_published_results(self):
        path = self.store.videos_dir('driver') / 'test.mp4'
        path.touch()
        key = stub_link(self.store, 'driver')
        tracks = dict(video=dict(id=key, fps=10), start_frame=1, end_frame=2,
                      cars=[dict(id=1, samples=[dict(frame=1, x=4, y=1, observed=True),
                                                dict(frame=2, x=5, y=1, observed=True)])])
        publish_tracks(self.store, 'driver', key, tracks)
        before = self.saved('driver', key)
        tracks['cars'][0]['samples'][0]['x'] = float('nan')
        with self.assertRaises(ValueError):
            publish_tracks(self.store, 'driver', key, tracks)
        for failure in ("BEFORE INSERT ON analysis", "BEFORE INSERT ON lap"):
            # A failed or killed commit leaves the previous analysis and no staged samples.
            tracks['cars'][0]['samples'][0]['x'] = 6
            catalogue = self.store.recording('driver', key).catalogue
            with catalogue.transaction(write=True) as db:
                db.execute(f"CREATE TRIGGER stop {failure} BEGIN SELECT RAISE(ABORT, 'stopped'); END")
            with patch('src.web.services.result_service._measured',
                       return_value=Measured([(1, 1, 2., 1., 1., False, 0, None)], [], None, None)), \
                    self.assertRaises(CatalogueUnavailable):
                publish_tracks(self.store, 'driver', key, tracks)
            with catalogue.transaction(write=True) as db:
                db.execute('DROP TRIGGER stop')
            self.assertEqual(self.saved('driver', key), before)
        with patch('src.web.services.result_service.ResultService.commit', side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            publish_tracks(self.store, 'driver', key, tracks)
        orphan = self.store.recording('driver', key).tracks_file('f' * 24)
        orphan.write_text('{}')
        # A process killed between writing the samples and committing the row is cleaned on the next start.
        self.store = RecordingStore(self.store.data_root)
        self.assertEqual(self.saved('driver', key), before)
        self.assertEqual(self.store.recording('driver', key).read_tracks()['cars'][0]['samples'][0]['x'], 4)
        with self.assertRaises(HTTPException) as denied:
            self.store.recording('other', key)
        self.assertEqual(denied.exception.status_code, 404)

    def test_recovery_cannot_republish_raw_tracks_under_a_run_link(self):
        path = self.store.videos_dir('driver') / 'race.mp4'
        path.touch()
        asset = self.store.asset_id(path.name)
        workspace = ActivityWorkspace(self.store, 'driver')
        with patch('src.web.services.media.video_metadata', return_value={'frames': 10}):
            session, _ = workspace.import_session('Practice', date.today(), asset)
        link = session.runs[0].sources[0].id
        with self.assertRaises(HTTPException) as foreign:
            publish_tracks(self.store, 'driver', link, dict(video=dict(id=asset), cars=[], start_frame=0, end_frame=9))
        self.assertEqual(foreign.exception.status_code, 409)
        self.assertEqual(self.saved('driver', link), ('none', {}))
        # Samples copied in from the raw asset after publication are still foreign.
        analysis = publish_tracks(self.store, 'driver', link,
                                  dict(video=dict(id=link), cars=[], start_frame=0, end_frame=9))
        self.store.recording('driver', link).tracks_file(analysis).write_text(
            json.dumps(dict(video=dict(id=asset), cars=[], start_frame=0, end_frame=9)))
        before = self.saved('driver', link)
        queue = TrackingJobs(self.store)
        self.addCleanup(queue.shutdown)
        with patch('src.web.services.tracking_jobs.review_gaps') as review:
            recording = self.store.recording('driver', link)
            job = queue.enqueue(recording, AnalysisOptions(rf_detr=False), setup=recording.setup().version)
            # The single worker completes recovery before this barrier.
            queue._executor.submit(lambda: None).result(timeout=5)
            review.assert_not_called()
        status = queue.status('driver', job['id'])
        self.assertEqual(status['status'], 'error')
        self.assertEqual(status['message'], 'The saved report does not match this Run source.')
        self.assertEqual(self.saved('driver', link), before)

    def test_recovery_rechecks_the_original_run_before_publication(self):
        video = self.store.videos_dir('driver') / 'race.mp4'
        video.touch()
        workspace = ActivityWorkspace(self.store, 'driver')
        with patch('src.web.services.media.video_metadata', return_value={'frames': 10}):
            session, version = workspace.import_session('Practice', date.today(), self.store.asset_id(video.name))
        other = Run('b' * 24, 'Another Run')
        workspace.catalogue.save(session.add_run(other), version)
        link = session.runs[0].sources[0].id
        recording = self.store.recording('driver', link)
        publish_tracks(self.store, 'driver', link, dict(video=dict(id=link), start_frame=1, end_frame=2,
                                                        cars=[dict(id=1, samples=[dict(frame=1), dict(frame=2)])]))
        before = self.saved('driver', link)

        def rebind(path, result, *args, **kwargs):
            # The file, clip and report ID are unchanged. Only the owning Run differs.
            result['changed'] = True
            with workspace.catalogue.transaction(write=True) as db:
                db.execute('UPDATE run_sources SET run=? WHERE id=?', (other.id, link))

        queue = TrackingJobs(self.store)
        self.addCleanup(queue.shutdown)
        with patch('src.web.services.tracking_jobs.review_gaps', rebind):
            job = queue.enqueue(recording, AnalysisOptions(rf_detr=False), setup=recording.setup().version)
            queue._executor.submit(lambda: None).result(timeout=5)
        self.assertEqual(self.store.recording('driver', link).source.run_id, other.id)
        with self.assertRaises(HTTPException) as hidden:
            queue.status('driver', job['id'])
        self.assertEqual(hidden.exception.status_code, 404)
        with workspace.catalogue.transaction() as db:
            status = json.loads(db.execute('SELECT snapshot FROM tracking_receipts WHERE id=?',
                                           (job['id'],)).fetchone()[0])
        self.assertEqual((status['status'], status['message']), ('error', 'Recording not found.'))
        self.assertEqual(self.saved('driver', link), before)
        with self.assertRaises(HTTPException) as stale:
            queue.enqueue(recording, AnalysisOptions(rf_detr=False), setup=recording.setup().version)
        self.assertEqual(stale.exception.status_code, 404)
        self.assertEqual(queue.active('driver'), [])

    def test_find_defaults_to_the_link_and_rejects_background_frames_from_another_clip(self):
        video = self.store.videos_dir('driver') / 'race.mp4'
        video.touch()
        workspace = ActivityWorkspace(self.store, 'driver')
        run = Run('b' * 24, 'Middle clip')
        session = ActivitySession('a' * 24, 'Practice', date.today(), runs=(run,))
        version = workspace.catalogue.save(session)
        app, queue = FastAPI(), TrackingJobs(self.store)
        self.addCleanup(queue.shutdown)
        register_tracking(app, lambda: 'driver', self.store, queue)
        with (
            TestClient(app) as client,
            patch('src.web.services.media.video_metadata', return_value=dict(frames=12, fps=20)),
            patch('src.web.routes.tracking.available', return_value=True),
            patch('src.web.routes.tracking.find_cars', return_value=dict(candidates=[])),
            patch('src.web.services.media.read_frame', return_value=np.zeros((8, 8, 3), np.uint8)) as read,
        ):
            linked, _ = workspace.attach(session.id, run.id, self.store.asset_id(video.name), 4, 7, version)
            url = '/api/videos/' + linked.runs[0].sources[0].id + '/find'
            for params in (dict(frame=3), dict(frame=7), dict(frame=4, start_frame=0), dict(frame=4, end_frame=8)):
                self.assertEqual(client.post(url, params=params).status_code, 422)
            read.assert_not_called()
            recording = self.store.recording('driver', linked.runs[0].sources[0].id)
            headers = {'X-RC-Setup': recording.setup().version}
            self.assertEqual(client.post(url, params=dict(frame=4), headers=headers).status_code, 200)
            self.assertEqual([call.args[1] for call in read.call_args_list], [4, 5, 7])

    def test_shutdown_and_job_isolation(self):
        (self.store.videos_dir('driver') / 'race.mp4').touch()
        video_id = stub_link(self.store, 'driver')
        publish_tracks(self.store, 'driver', video_id, dict(video=dict(id=video_id), start_frame=1, end_frame=2,
                                                            cars=[dict(id=1, samples=[dict(frame=1), dict(frame=2)])]))
        before = self.saved('driver', video_id)
        queue = TrackingJobs(self.store)
        self.addCleanup(queue.shutdown)
        started = threading.Event()
        workers = []

        def wait_for_cancel(path, result, cancel, progress, **kwargs):
            workers.append(threading.current_thread())
            progress(0.5, 'Checking gaps')
            started.set()
            if not cancel.wait(10):
                raise TimeoutError('Shutdown did not cancel recovery')

        with patch('src.web.services.tracking_jobs.review_gaps', wait_for_cancel):
            recording = self.store.recording('driver', video_id)
            job = queue.enqueue(recording, AnalysisOptions(rf_detr=False), setup=recording.setup().version)
            self.assertTrue(started.wait(5))
            jid = job['id']
            snapshot = queue.status('driver', jid)
            self.assertEqual(snapshot['progress'], 0.5)
            snapshot['status'] = 'done'
            self.assertEqual(queue.active('driver')[0]['status'], 'running')
            self.assertEqual(queue.active('another'), [])
            for operation in (queue.status, queue.cancel):
                with self.assertRaises(HTTPException) as denied:
                    operation('another', jid)
                self.assertEqual(denied.exception.status_code, 404)
            with queue.idle_recording('another', video_id, 'Busy'):
                pass
            with queue.idle_recording('driver', 'other', 'Busy'):
                pass
            with self.assertRaises(HTTPException) as busy:
                with queue.idle_recording('driver', video_id, 'Busy'):
                    self.fail('Recording should be busy')
            self.assertEqual(busy.exception.status_code, 409)
            queue.shutdown()
        self.assertFalse(workers[0].is_alive())
        self.assertEqual(queue.status('driver', jid)['status'], 'cancelled')
        self.assertEqual(queue.active('driver'), [])
        self.assertEqual(self.saved('driver', video_id), before)

    def test_capture_and_scans_share_admission_in_both_directions(self):
        from concurrent.futures import ThreadPoolExecutor
        queue = TrackingJobs(self.store)
        self.addCleanup(queue.shutdown)
        started, release = threading.Event(), threading.Event()
        def scan():
            started.set()
            release.wait(5)
            raise ValueError('no image')
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(queue.detect, scan)
            try:
                self.assertTrue(started.wait(3))
                with self.assertRaises(HTTPException) as busy:
                    queue.reserve_capture()
                self.assertEqual(busy.exception.status_code, 409)
            finally:
                release.set()
            with self.assertRaises(ValueError):
                pending.result()
        queue.reserve_capture()
        with self.assertRaises(HTTPException) as busy:
            queue.detect(lambda: {})
        self.assertEqual(busy.exception.status_code, 409)
        queue.release_capture()
        self.assertEqual(queue.detect(lambda: 7), 7)

    def test_closed_queue_does_not_advertise_rejected_work(self):
        queue = TrackingJobs(self.store)
        queue.shutdown()
        path = self.store.videos_dir('driver') / 'race.mp4'
        path.touch()
        recording = self.store.recording('driver', stub_link(self.store, 'driver'))
        with self.assertRaises(RuntimeError):
            queue.enqueue(recording, AnalysisOptions(rf_detr=False), setup=recording.setup().version)
        with self.assertRaises(RuntimeError):
            queue.detect(lambda: {})
        self.assertEqual(queue.active('driver'), [])

    def test_late_observations_respect_resume_offset_and_observed_samples(self):
        def row(i):
            return SimpleNamespace(
                frame_idx=i, point=(1, 2), bbox=(0, 0, 4, 4), state='tracked', observed=True
            )

        samples = [{'frame': i, 'observed': i != 43} for i in range(40, 45)]
        result = {'cars': [{'samples': samples}]}
        joint = SimpleNamespace(revisions={0: [row(1), row(2)]}, reid_hits={0})
        append_samples(result, [row(3)], 45, 42, joint, None)
        self.assertEqual([s['frame'] for s in samples], list(range(40, 46)))
        self.assertTrue(samples[3]['observed'])
        self.assertEqual(samples[4], {'frame': 44, 'observed': True})
        self.assertTrue(samples[5]['reidentified'])
        self.assertEqual(joint.revisions, {})
