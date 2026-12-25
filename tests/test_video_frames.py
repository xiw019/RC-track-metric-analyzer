"""Check visible frame counts for existing, converted and damaged MP4 recordings."""
from itertools import repeat
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from run_fixture import RunClient, publish_tracks

from src.core.bidirectional import refine
from src.core.encoding import encoder
from src.core.frame_reader import read_frames
from src.core.rf_recovery import recover
from src.web.api import create_api
from src.web.services import media


def ffmpeg(*args):
    subprocess.run([encoder(), '-nostdin', '-v', 'error', *args], check=True, timeout=30,
                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def gap(frames=60, missing=2):
    rows = []
    for i in range(57 - missing, 60):
        seen = i < 59 - missing or i == 59
        rows.append(dict(frame=i, x=60, y=40, bbox=[50, 34, 20, 12], observed=seen,
                         state='tracked' if seen else 'lost'))
    return dict(video=dict(frames=frames, width=160, height=96, fps=30), cars=[dict(id=1, samples=rows)])


class VideoFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        whole, cut = root / 'original.mp4', root / 'trimmed.mp4'
        ffmpeg('-f', 'lavfi', '-i', 'testsrc2=size=160x96:rate=30:duration=6',
               '-c:v', 'libx264', '-g', '60', '-bf', '0', '-movflags', '+faststart', whole)
        # The cut starts 12 frames into a GOP. The edit list hides those samples.
        ffmpeg('-ss', '0.4', '-i', whole, '-t', '2', '-c', 'copy', '-movflags', '+faststart', cut)
        cls.original, cls.trimmed = whole.read_bytes(), cut.read_bytes()

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / 'users' / 'local' / 'videos' / 'race.mp4'
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(self.trimmed)

    def test_metadata_and_random_access_agree_with_sequential_decode(self):
        cap = cv2.VideoCapture(str(self.path))
        try:
            self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 72)
            count = 0
            while cap.grab():
                count += 1
        finally:
            cap.release()
        self.assertEqual(count, 60)
        meta = media.video_metadata(self.path)
        self.assertEqual(meta, dict(frames=count, fps=30, duration=2, width=160, height=96))
        last = meta['frames'] - 1
        np.testing.assert_array_equal(media.read_frame(self.path, last), read_frames(self.path, [last])[0])
        self.assertEqual(self.path.read_bytes(), self.trimmed)

    def track(self, client, url, body):
        response = client.post(url + '/track', json=body)
        response.raise_for_status()
        deadline = time.monotonic() + 15
        while True:
            job = client.get('/api/jobs/' + response.json()['id']).json()
            if job['status'] not in ('queued', 'running') or time.monotonic() >= deadline:
                break
            time.sleep(.025)
        return job

    def test_existing_recording_uses_the_last_visible_frame_for_tracking(self):
        with patch.dict(os.environ, RC_STUDIO_DATA=str(self.root)):
            app = create_api(desktop=True, serve_frontend=False)
        client = self.enterContext(RunClient(app, self.root, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)))
        url = '/api/videos/' + client.import_run()
        self.assertEqual(client.get(url + '/frames/59').status_code, 200)
        outside = client.get(url + '/frames/60')
        self.assertEqual(outside.status_code, 422)
        self.assertIn('outside', outside.json()['detail'])
        body = dict(frame=0, cars=[dict(id=1, name='Red', bbox=[40, 32, 20, 12])], bidirectional=False)
        for invalid in (dict(frame=59), dict(end_frame=60)):
            self.assertEqual(client.post(url + '/track', json=dict(body, **invalid)).status_code, 422)
        job = self.track(client, url, body)
        self.assertEqual(job['status'], 'done', job)
        result = client.get(url + '/results').json()
        self.assertEqual((result['end_frame'], result['video']['frames']), (59, 60))
        self.assertEqual([row['frame'] for row in result['cars'][0]['samples']], list(range(60)))

        # Earlier workers saved the container count even on successful short runs.
        link = result['video']['id']
        recording = client.links[link]
        before = recording.read_tracks()
        before['video']['frames'] = 72
        publish_tracks(client.store, 'local', link, before)
        resume = dict(body, frame=30, keep_prefix=True)
        self.assertEqual(self.track(client, url, resume)['status'], 'done')
        after = recording.read_tracks()
        self.assertEqual(after['video']['frames'], 60)
        self.assertEqual(after['corrected_frame'], 30)
        self.assertEqual(after['cars'][0]['samples'][:30], before['cars'][0]['samples'][:30])
        before['video']['frames'] = 71
        published = publish_tracks(client.store, 'local', link, before)
        self.assertEqual(self.track(client, url, resume)['status'], 'error')
        self.assertEqual(recording.tracks_version(), published)
        self.assertEqual(recording.read_tracks(), before)

    def test_preview_and_conversion_keep_the_final_frame_duration(self):
        from src.web.preview import make_preview, normalise_video

        for index, rate in enumerate(('20', '30000/1001')):
            with self.subTest(rate=rate):
                source = self.root / f'camera-{index}.avi'
                ffmpeg('-f', 'lavfi', '-i', f'testsrc2=size=160x96:rate={rate}',
                       '-frames:v', '67', '-c:v', 'mjpeg', source)
                meta = media.video_metadata(source)
                preview = make_preview(source, source.with_suffix('.preview.mp4'), meta)
                converted = normalise_video(source, meta['fps'])
                for output in (preview, converted):
                    self.assertEqual(media.video_metadata(output), meta)
                    self.assertIsNotNone(media.read_frame(output, 66))

    def test_conversion_and_preview_do_not_duplicate_a_frame_at_a_timestamp_gap(self):
        from src.web.preview import make_preview, normalise_video

        original = self.root / 'gapped.mp4'
        ffmpeg('-f', 'lavfi', '-i', 'testsrc2=size=160x96:rate=30:duration=6',
               '-vf', r'setpts=PTS+gte(N\,30)', '-fps_mode', 'passthrough',
               '-c:v', 'libx264', '-g', '60', '-bf', '0', original)
        ffmpeg('-y', '-ss', '0.4', '-i', original, '-t', '2', '-c', 'copy', '-movflags', '+faststart', self.path)
        meta = media.video_metadata(self.path)
        self.assertEqual(meta['frames'], 59)
        preview = make_preview(self.path, self.root / 'preview.mp4', meta)
        converted = normalise_video(self.path, meta['fps'])
        for output in (preview, converted):
            self.assertEqual(media.video_metadata(output), meta)

    def test_truncated_upload_cannot_publish_a_partial_conversion(self):
        with patch.dict(os.environ, RC_STUDIO_DATA=str(self.root)):
            app = create_api(desktop=True, serve_frontend=False)
        with TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)) as client:
            damaged = self.trimmed[:len(self.trimmed) * 3 // 4]
            response = client.post('/api/videos', files={'file': ('cut.mp4', damaged, 'video/mp4')})
            self.assertEqual(response.status_code, 422)
            self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_normal_clip_needs_no_ffmpeg_and_replacement_invalidates_cache(self):
        self.path.write_bytes(self.original)
        with patch('subprocess.run', side_effect=AssertionError('Unexpected FFmpeg scan')):
            meta = media.video_metadata(self.path)
            self.assertEqual(meta['frames'], 180)
            meta['frames'] = 1
            with patch.object(cv2, 'VideoCapture', side_effect=AssertionError('Cache miss')):
                self.assertEqual(media.video_metadata(self.path)['frames'], 180)
        self.path.write_bytes(self.trimmed)
        self.assertEqual(media.video_metadata(self.path)['frames'], 60)

    def test_missing_encoder_timeout_or_incomplete_progress_cannot_prove_a_shorter_count(self):
        partial = subprocess.CompletedProcess([], 0, stdout=b'frame=60\nprogress=continue\n', stderr=b'')
        for name, outcome in (('missing', FileNotFoundError()), ('timeout', subprocess.TimeoutExpired('ffmpeg', 1)),
                              ('partial', partial)):
            path = self.root / f'{name}.mp4'
            path.write_bytes(self.trimmed)
            with self.subTest(name=name):
                with patch('src.core.video_frames._run_probe', side_effect=repeat(outcome)):
                    self.assertEqual(media.video_metadata(path)['frames'], 72)
                    with self.assertRaises(ValueError):
                        refine(path, gap(), Event(), Mock())
                self.assertEqual(media.video_metadata(path)['frames'], 60)

    def test_cancel_during_cold_probe_reaps_the_process_before_model_loading(self):
        cancel = Event()

        def wait(timeout=None):
            if timeout is not None:
                cancel.set()
                raise subprocess.TimeoutExpired('ffmpeg', timeout)
            return b'', b''

        result = gap(missing=12)
        with patch('src.core.video_frames.subprocess.Popen') as start, patch('src.core.rf_recovery.load_detector') as load:
            process = start.return_value.__enter__.return_value
            process.returncode = None
            process.communicate.side_effect = wait
            self.assertIs(recover(self.path, result, cancel, Mock(), confirm=True), result)
            process.kill.assert_called_once_with()
            process.communicate.assert_called_with()
            load.assert_not_called()
        self.assertNotIn('recovery', result)
        self.assertEqual(media.video_metadata(self.path)['frames'], 60)

    def test_damaged_tail_must_not_become_a_shorter_valid_clip(self):
        self.path.write_bytes(self.trimmed[:len(self.trimmed) * 3 // 4])
        self.assertEqual(media.video_metadata(self.path)['frames'], 72)
        with self.assertRaises(ValueError):
            read_frames(self.path, [59])

    def test_recovery_accepts_displayed_and_legacy_counts_but_rejects_wrong_sources(self):
        for operation, key in ((refine, 'bidirectional'), (recover, 'recovery')):
            for frames in (60, 72):
                with self.subTest(operation=key, frames=frames):
                    with patch('src.core.rf_recovery.load_detector', return_value=Mock(return_value=None)):
                        result = operation(self.path, gap(frames), Event(), Mock())
                    self.assertEqual(result[key]['attempted'], 2)
            for mismatch in (dict(frames=59), dict(frames=61), dict(width=161), dict(height=95)):
                with self.subTest(operation=key, mismatch=mismatch):
                    result = gap()
                    result['video'].update(mismatch)
                    with patch('src.core.rf_recovery.load_detector') as load, self.assertRaises(ValueError):
                        operation(self.path, result, Event(), Mock())
                    load.assert_not_called()

    def test_long_gap_rejects_the_wrong_source_before_loading_the_detector(self):
        with patch('src.core.rf_recovery.load_detector', side_effect=AssertionError('Wrong recording')):
            with self.assertRaises(ValueError):
                recover(self.path, gap(frames=59, missing=12), Event(), Mock(), confirm=True)
