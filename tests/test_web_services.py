"""Boundary checks for the recording store and tracking worker."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException

from src.web.services.recording_store import RecordingStore
from src.web.services.tracking_jobs import TrackingJobs, public_job
from src.web.services.tracking_samples import append_samples


class ServiceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = RecordingStore(Path(temporary.name))

    def test_invalid_replacement_preserves_published_results(self):
        path = self.store.videos_dir('driver') / 'test.mp4'
        path.touch()
        (key,) = self.store.listing('driver')
        result = self.store.artifact('driver', key, 'tracks.json')
        self.store.atomic_json(result, {'frame': 4})
        with self.assertRaises(ValueError):
            self.store.atomic_json(result, {'frame': float('nan')})
        self.assertEqual(json.loads(result.read_text()), {'frame': 4})
        self.assertFalse(result.with_suffix('.tmp').exists())
        with self.assertRaises(HTTPException) as denied:
            self.store.artifact('other', key, 'tracks.json')
        self.assertEqual(denied.exception.status_code, 404)

    def test_shutdown_and_job_isolation(self):
        queue = TrackingJobs(self.store)
        self.addCleanup(queue.shutdown)
        cancel = threading.Event()
        queue.jobs['demo'] = {'_user': 'driver', '_cancel': cancel, 'status': 'running'}
        self.assertEqual(public_job(queue.find_job('demo', 'driver')), {'status': 'running'})
        with self.assertRaises(HTTPException) as denied:
            queue.find_job('demo', 'another')
        self.assertEqual(denied.exception.status_code, 404)
        queue.shutdown()
        self.assertTrue(cancel.is_set())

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
