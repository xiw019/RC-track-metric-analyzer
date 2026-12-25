"""Restart a real worker on a disposable Run. No inference or device is needed."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from browser_fixture import measured_run, seed
from run_fixture import publish_tracks
from src.web.api import create_api
from src.web.schemas import AnalysisOptions
from src.web.services.activity_catalogue import ActivityCatalogue
from src.web.services.recording_store import RecordingStore
from src.web.services.result_service import ResultService
from src.web.services.tracking_jobs import TrackingJobs


def stop_worker(root, link, point):
    """Exit on either side of the commit point, bypassing all Python cleanup."""
    store = RecordingStore(root)
    queue = TrackingJobs(store)
    recording = store.recording('local', link)
    commit = ResultService.commit

    def stop(service, staged, **kwargs):
        if point == 'after':
            commit(service, staged, **kwargs)
        os._exit(73)

    def stop_at_entry(queue, job, body):
        (root / 'job').write_text(job.id)
        if point == 'cancel':
            queue.cancel('local', job.id)
            os._exit(73)
        if point == 'queued':
            os._exit(73)
        execute(queue, job, body)

    execute = TrackingJobs._execute
    with patch.object(TrackingJobs, '_execute', stop_at_entry), patch.object(ResultService, 'commit', stop), \
            patch('src.web.services.tracking_jobs.review_gaps'):
        queue.enqueue(recording, AnalysisOptions(rf_detr=False), setup=recording.setup().version)
        queue._executor.submit(lambda: None).result(timeout=15)
        raise AssertionError('Worker never reached the interruption point.')


class JobRestartTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        measured_run(self.root, *seed(self.root))
        self.home = self.root / 'users' / 'local'
        self.catalogue = ActivityCatalogue(self.home)
        (self.session, self.version), = self.catalogue.activities()
        self.run, = self.session.runs
        self.link = self.run.sources[0].id
        self.url = '/api/videos/' + self.link + '/last-job'
        self.store = RecordingStore(self.root)
        self.recording = self.store.recording('local', self.link)
        self.before = self.recording.tracks_version()

    def client(self):
        with patch.dict(os.environ, RC_STUDIO_DATA=str(self.root)):
            app = create_api(desktop=True, serve_frontend=False)
        return TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000))

    def standings(self):
        with self.client() as client:
            board = client.get(f'/api/activities/{self.session.id}/standings').raise_for_status().json()
        return [lap['duration'] for entry in board['entries'] for lap in entry['laps']]

    def crash(self, point):
        project = Path(__file__).resolve().parents[1]
        command = ('import sys; from pathlib import Path; '
                   'sys.path[:0]=[sys.argv[1],sys.argv[1]+"/tests"]; '
                   'from test_job_restart import stop_worker; '
                   'stop_worker(Path(sys.argv[2]),sys.argv[3],sys.argv[4])')
        worker = subprocess.run([sys.executable, '-B', '-c', command, str(project), str(self.root),
                                 self.link, point], timeout=40)
        self.assertEqual(worker.returncode, 73)
        return (self.root / 'job').read_text()

    def reopened(self, job_id):
        with self.client() as client:
            self.assertEqual(client.get('/api/jobs').json(), [])
            job = client.get('/api/jobs/' + job_id).raise_for_status().json()
            self.assertEqual((job['session_id'], job['run_id'], job['video_id']),
                             (self.session.id, self.run.id, self.link))
            self.assertEqual(client.get(self.url).raise_for_status().json(), job)
            self.assertEqual(client.post('/api/jobs/' + job_id + '/cancel').json(), job)
            return job

    def test_stopped_before_commit_cannot_claim_a_prior_identical_report(self):
        for point in ('queued', 'before'):
            with self.subTest(point=point):
                job = self.reopened(self.crash(point))
                self.assertEqual(job['status'], 'error')
                self.assertTrue(job['interrupted'])
                self.assertNotIn('tracks_version', job)
                self.assertEqual(self.recording.tracks_version(), self.before)
                # The restart discarded the samples the dead worker had staged.
                self.assertEqual([path.name for path in self.recording.folder.glob('tracks-*')],
                                 [f'tracks-{self.before}.json'])
                self.assertEqual(len(self.standings()), 2)

    def test_crash_after_commit_recovers_only_that_exact_generation(self):
        job_id = self.crash('after')
        job = self.reopened(job_id)
        self.assertEqual(job['status'], 'done')
        self.assertEqual(job['tracks_version'], self.recording.tracks_version())
        self.assertNotEqual(job['tracks_version'], self.before)
        self.assertEqual(job['tracks_version'], job_id)
        # The committed analysis carries its laps. No report read is needed after the restart.
        self.assertEqual(len(self.standings()), 2)
        publish_tracks(self.store, 'local', self.link, self.recording.read_tracks())
        changed = self.reopened(job_id)
        self.assertEqual(changed['status'], 'error')
        self.assertEqual(changed['conflict'], 'tracks')

    def test_terminal_results_are_scoped_to_the_original_owner_and_binding(self):
        with self.client() as client:
            self.assertIsNone(client.get(self.url).raise_for_status().json())
        job = self.run_job()
        self.assertEqual(self.reopened(job['id']), job)
        with self.client() as client:
            self.assertEqual(client.get(self.url, headers={'X-RC-Run': 'other'}).status_code, 404)
        queue = TrackingJobs(self.store)
        self.addCleanup(queue.shutdown)
        with self.assertRaises(HTTPException) as denied:
            queue.status('other', job['id'])
        self.assertEqual(denied.exception.status_code, 404)
        self.assertFalse((self.home.parent / 'other').exists())
        entry, _ = self.catalogue.move_to_trash(self.session, self.version, 0)
        with self.client() as client:
            self.assertEqual(client.get('/api/jobs/' + job['id']).status_code, 404)
        self.catalogue.restore(entry)
        self.assertEqual(self.reopened(job['id']), job)
        with self.catalogue.transaction(write=True) as db:
            db.execute('UPDATE recording_views SET modified=modified+1 WHERE id=?', (self.link,))
        with self.client() as client:
            self.assertEqual(client.get('/api/jobs/' + job['id']).status_code, 404)

    def run_job(self, *, cancel=False, error=False):
        queue = TrackingJobs(self.store)
        self.addCleanup(queue.shutdown)
        with patch.object(queue._executor, 'submit') as submit:
            job = queue.enqueue(self.recording, AnalysisOptions(rf_detr=False),
                                setup=self.recording.setup().version)
        execute, queued, body = submit.call_args.args
        if cancel:
            queue.cancel('local', job['id'])
        with patch('src.web.services.tracking_jobs.review_gaps',
                   side_effect=ValueError('Bad frame') if error else None):
            execute(queued, body)
        return queue.status('local', job['id'])

    def test_history_retains_cancel_and_failure_without_replaying_them(self):
        with patch('src.web.services.tracking_jobs._HISTORY_LIMIT', 2):
            old = self.run_job(cancel=True)
            cancelled = self.run_job(cancel=True)
            failed = self.run_job(error=True)
        self.assertEqual(cancelled['status'], 'cancelled')
        self.assertEqual(failed['status'], 'error')
        with self.client() as client:
            self.assertEqual(client.get('/api/jobs/' + old['id']).status_code, 404)
            self.assertEqual(client.get('/api/jobs/' + cancelled['id']).json(), cancelled)
            self.assertEqual(client.get(self.url).json(), failed)
        self.assertEqual(self.recording.tracks_version(), self.before)

    def test_terminal_polling_respects_archive_even_when_the_final_write_fails(self):
        queue = TrackingJobs(self.store)
        self.addCleanup(queue.shutdown)
        for fail_write in (False, True):
            for cancel in (False, True):
                with self.subTest(cancel=cancel, fail_write=fail_write):
                    if fail_write:
                        with self.catalogue.transaction(write=True) as db:
                            db.execute("""CREATE TRIGGER no_finish BEFORE UPDATE OF snapshot ON tracking_receipts
                                BEGIN SELECT RAISE(ABORT, 'disk full'); END""")
                    with patch.object(queue._executor, 'submit') as submit:
                        job = queue.enqueue(self.recording, AnalysisOptions(rf_detr=False),
                                            setup=self.recording.setup().version)
                    execute, queued, body = submit.call_args.args
                    if cancel:
                        queue.cancel('local', job['id'])
                    with patch('src.web.services.tracking_jobs.review_gaps',
                               side_effect=None if cancel else ValueError('Bad frame')):
                        execute(queued, body)
                    if fail_write:
                        with self.catalogue.transaction(write=True) as db:
                            db.execute('DROP TRIGGER no_finish')
                    result = queue.status('local', job['id'])
                    self.assertEqual(result['status'], 'cancelled' if cancel else 'error')
                    if not cancel:
                        self.assertEqual(result['message'], 'Bad frame')
                    self.assertEqual(queue.last(self.recording), result)
                    entry, _ = self.catalogue.move_to_trash(*self.catalogue.get(self.session.id), 0)
                    for read in (queue.cancel, queue.status):
                        with self.assertRaises(HTTPException) as denied:
                            read('local', job['id'])
                        self.assertEqual(denied.exception.status_code, 404)
                    self.catalogue.restore(entry)
                    self.assertEqual(queue.status('local', job['id']), result)

    def test_cancel_acknowledged_before_worker_exit_survives_process_loss(self):
        cancelled = self.reopened(self.crash('cancel'))
        self.assertEqual(cancelled['status'], 'cancelled')
        self.assertEqual(self.recording.tracks_version(), self.before)

    def test_checkpoint_failure_blocks_publication_but_not_a_subsequent_retry(self):
        self.run_job(cancel=True)
        with self.catalogue.transaction(write=True) as db:
            db.execute("""CREATE TRIGGER no_receipt BEFORE INSERT ON analysis
                          BEGIN SELECT RAISE(ABORT, 'disk full'); END""")
        failed = self.run_job()
        self.assertEqual(failed['status'], 'error')
        self.assertEqual(self.reopened(failed['id']), failed)
        self.assertEqual(self.recording.tracks_version(), self.before)
        self.assertEqual([path.name for path in self.recording.folder.glob('tracks-*')],
                         [f'tracks-{self.before}.json'])
        with self.catalogue.transaction(write=True) as db:
            db.execute('DROP TRIGGER no_receipt')
        self.assertEqual(self.run_job()['status'], 'done')
