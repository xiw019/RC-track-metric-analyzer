import asyncio
from contextlib import closing
import csv
import io
import os
import sqlite3
import subprocess
import tempfile
import time
import unittest
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from src.core.hybrid_tracker import HybridTrackSample
from pathlib import Path
import cv2
import numpy as np
from fastapi import Request
from run_fixture import RunClient, act_as, save_setup
from src.web.api import create_api
from src.web.measurements import analyse
from src.web.schemas import Calibration

class StudioTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.app = create_api(self.root, serve_frontend=False)
        self.client = RunClient(self.app, self.root)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.login('alice')
        source = self.root/'source.avi'
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 20, (160, 100))
        for n in range(12):
            frame = np.zeros((100,160,3), np.uint8)
            cv2.rectangle(frame, (20+n*2,40), (40+n*2,55), (30,230,230), -1)
            writer.write(frame)
        writer.release()
        self.payload = source.read_bytes()
        response = self.client.post('/api/videos', files={'file':('race.avi',self.payload,'video/x-msvideo')})
        self.assertEqual(response.status_code,200,response.text)
        self.id = self.client.import_run(response.json()['id'])

    def login(self,name):
        """Act as another library owner. The product has one, but services scope every read by owner."""
        act_as(self.app, name)

    def test_recording_isolation_between_owners(self):
        self.assertEqual(self.client.get(f'/api/videos/{self.id}/frames/0').status_code,200)
        self.login('bobby')
        self.assertEqual(self.client.get('/api/videos').json(),[])
        self.assertEqual(self.client.get(f'/api/videos/{self.id}').status_code,404)
        self.login('alice')
        self.assertEqual(self.client.get(f'/api/videos/{self.id}/frames/0').status_code,200)

    def test_duplicate_recordings_report_separate_saved_results(self):
        other = self.client.post('/api/videos', files={'file': ('race.avi', self.payload, 'video/x-msvideo')})
        second = self.client.import_run(other.json()['id'])
        self.assertNotEqual(self.id, second)
        self.wait_for_result(self.client.post('/api/videos/' + self.id + '/track', json=dict(
            frame=0, cars=[dict(id=1, name='Amber', bbox=[20, 40, 20, 15])])))
        sessions = self.client.get('/api/activities').raise_for_status().json()
        tracked = {s['id']: s['tracked'] for a in sessions for r in a['runs'] for s in r['sources']}
        self.assertEqual(tracked, {self.id: True, second: False})
        assets = self.client.get('/api/videos').raise_for_status().json()
        self.assertEqual(len(assets), 2)
        self.assertTrue(all(set(row) == {'id', 'name'} for row in assets))
        self.assertFalse(set(tracked).intersection(row['id'] for row in assets))

    def test_trimmed_phone_clip_is_converted_to_shown_frames(self):
        from src.web.preview import encoder
        whole, trimmed = self.root/'whole.mp4', self.root/'trimmed.mov'
        make = lambda *a: subprocess.run([encoder(), '-loglevel', 'error', '-nostdin', '-y', *a], check=True)
        make('-f', 'lavfi', '-i', 'testsrc2=size=160x96:rate=60:duration=2', '-c:v', 'libx264',
             '-g', '60', '-bf', '2', str(whole))
        # A stream copy from a cut keeps hidden frames before it, like the iPhone's trim.
        make('-ss', '0.5', '-i', str(whole), '-c', 'copy', str(trimmed))
        cap = cv2.VideoCapture(str(trimmed))
        self.assertGreater(cap.get(cv2.CAP_PROP_FRAME_COUNT), 90)
        cap.release()
        response = self.client.post('/api/videos', files={'file':('clip.MOV',trimmed.read_bytes(),'video/quicktime')})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertTrue(body['name'].endswith('_clip.mp4'))
        self.assertEqual((body['frames'], body['fps']), (90, 60))
        info = self.client.get('/api/videos/' + self.client.import_run(body['id']))
        self.assertEqual(info.status_code, 200)
        self.assertEqual(info.json()['frames'], 90)
        self.assertEqual(len(list(self.root.rglob('*.converting.mp4'))), 0)

    def test_preview_range_skips_busy_encoder_but_refreshes_stale_file(self):
        from src.web.services.recording_store import RecordingStore
        url = f'/api/videos/{self.id}/preview'
        folder = self.root/'users'/'alice'/'studio'/self.id
        folder.mkdir(parents=True, exist_ok=True)
        preview = folder/'preview.mp4'
        preview.write_bytes(b'ready preview')
        with patch('src.web.routes.recordings.make_preview') as encode, patch('src.web.services.media.video_metadata') as probe:
            with patch.object(RecordingStore, 'recording', autospec=True, side_effect=RecordingStore.recording) as resolve:
                response = self.client.get(url, headers={'Range': 'bytes=0-4'})
                self.assertEqual(resolve.call_count, 1)
            self.assertEqual(response.status_code, 206)
            self.assertEqual(response.content, b'ready')
            encode.assert_not_called()
            probe.assert_not_called()
            for suffix in ('preview', 'frames/0', 'bird/' + 'a' * 24 + '.jpg'):
                wrong = self.client.get(f'/api/videos/{self.id}/' + suffix, headers={'X-RC-Run': 'wrong'})
                self.assertEqual(wrong.status_code, 404)
            os.utime(preview, (10, 10))
            encode.side_effect = ValueError('encoding failed')
            self.assertEqual(self.client.get(url).status_code, 422)
            probe.assert_called_once()
            encode.assert_called_once()

    def test_shutdown_stops_encoder_and_preserves_previous_preview(self):
        url = f'/api/videos/{self.id}/preview'
        folder = self.root/'users'/'alice'/'studio'/self.id
        folder.mkdir(parents=True, exist_ok=True)
        preview = folder/'preview.mp4'
        preview.write_bytes(b'previous')
        os.utime(preview, (10, 10))
        partial = folder/'preview.building.mp4'

        def close_window(timeout):
            partial.write_bytes(b'incomplete')
            self.client.app.state.stop_previews.set()
            raise subprocess.TimeoutExpired('ffmpeg', timeout)

        with patch('src.web.preview.encoder', return_value='ffmpeg'), patch('src.web.preview.subprocess.Popen') as start:
            process = start.return_value.__enter__.return_value
            process.wait.side_effect = close_window
            self.assertEqual(self.client.get(url).status_code, 422)
            process.kill.assert_called_once()
            start.return_value.__exit__.assert_called_once()
            self.assertFalse(partial.exists())
            self.assertEqual(preview.read_bytes(), b'previous')
            # Pending requests must not start another encoder after shutdown.
            self.assertEqual(self.client.get(url).status_code, 422)
            start.assert_called_once()

    def test_invalid_inputs_and_cross_origin_are_rejected(self):
        before = self.client.get('/api/activities').json()
        self.assertEqual(self.client.post('/api/activities',json={'name':'Club','date':'2026-12-16'},
                                          headers={'Origin':'https://example.com'}).status_code,403)
        self.assertEqual(self.client.get('/api/activities').json(), before)
        self.assertEqual(self.client.get(f'/api/videos/{self.id}/frames/99').status_code,422)
        body={'frame':0,'cars':[{'id':1,'name':'Car','bbox':[-5,0,20,20]}]}
        self.assertEqual(self.client.post(f'/api/videos/{self.id}/track',json=body).status_code,422)
        bad={'points':[[0,0],[10,10],[20,20],[30,30]],'width':.5,'height':.5}
        self.assertEqual(self.client.put(f'/api/videos/{self.id}/calibration',json=bad).status_code,422)

    def test_custom_tile_grid_is_validated_before_saving(self):
        url = f'/api/videos/{self.id}'
        corners = [(0,0),(6,0),(6,4),(0,4)]
        indices = corners + [(i,j) for i in range(1,6) for j in range(1,4)]
        tiles = [[20+20*i,10+20*j,i,j] for i,j in indices]
        body = dict(points=[p[:2] for p in tiles[:4]], width=3, height=2,
                    use_grid=False, tile_points=tiles)
        response = self.client.put(url+'/calibration',json=body)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['tile_points'],tiles)
        inspected = self.client.post(url+'/calibration/inspect',json=body)
        self.assertEqual(inspected.status_code,200,inspected.text[:160])
        self.assertEqual(inspected.json()['reference'],0)
        self.assertEqual(inspected.json()['points'],tiles)
        self.assertEqual(len(inspected.json()['lines']),12)
        # Suggest and preview a draft without replacing the saved calibration.
        draft = body | dict(tile_points=None,reference=4)
        with patch('src.web.routes.calibration.detect_seams',return_value=tiles[4:]) as detect:
            result = self.client.post(url+'/calibration/detect',json=draft)
        self.assertEqual(result.json()['points'],tiles[4:])
        self.assertEqual(detect.call_args.args[0].shape,(100,160,3))
        self.assertEqual(detect.call_args.args[2:],(6,4))
        for change in (dict(reference=15),dict(width=1.25),dict(height=100)):
            self.assertEqual(self.client.post(url+'/calibration/detect',json=draft|change).status_code,422)
        self.assertEqual(self.client.get(url).json()['calibration']['reference'],0)
        for changes in [dict(use_grid=True),dict(width=2),dict(tile_points=tiles[:11]),
                        dict(tile_points=tiles+[tiles[-1]])]:
            self.assertEqual(self.client.put(url+'/calibration',json=body | changes).status_code,422)
        self.assertEqual(self.client.get(url).json()['calibration']['tile_points'],tiles)
        self.login('bobby')
        for route in ('inspect','detect'):
            self.assertEqual(self.client.post(url+'/calibration/'+route,json=body).status_code,404)

    def test_automatic_tile_grid_is_a_draft_until_saved(self):
        url = f'/api/videos/{self.id}'
        corners = [(0,0),(6,0),(6,4),(0,4)]
        tiles = [[20+20*i,10+20*j,i,j] for i,j in corners + [(i,j) for i in range(1,6) for j in range(1,4)]]
        found = dict(points=[t[:2] for t in tiles[:4]], cols=6, rows=4, tile_points=tiles, found=len(tiles))
        with patch('src.web.routes.calibration.detect_grid',return_value=found) as detect:
            result = self.client.post(url+'/calibration/auto?reference=4')
            self.assertEqual(detect.call_count, 1)
            self.assertFalse(detect.call_args.kwargs['dotted'])
            retry = self.client.post(url+'/calibration/auto?reference=4&dotted=true')
            self.assertTrue(detect.call_args.kwargs['dotted'])
            self.assertEqual(retry.json(), result.json())
        self.assertEqual(result.status_code,200,result.text)
        self.assertEqual(detect.call_args.args[0].shape,(100,160,3))
        draft = result.json()
        self.assertEqual((draft['width'],draft['height'],draft['reference']),(3,2,4))
        self.assertEqual(draft['tile_points'],tiles)
        self.assertEqual(draft['fit']['used'],len(tiles))
        preview = draft['inspection']
        self.assertEqual(preview['reference'], 4)
        self.assertEqual(preview['points'], tiles)
        self.assertEqual(preview['fit'], draft['fit'])
        self.assertTrue(preview['lines'])
        self.assertEqual(len(preview['projected']), len(tiles))
        # A failed fit must not prevent a search for a different seam pattern.
        views = [np.zeros((100, 160, 3), np.uint8), np.ones((100, 160, 3), np.uint8)]
        with patch('src.web.routes.calibration.grid_views', return_value=iter(views)) as read, \
                patch('src.web.routes.calibration.detect_grid', side_effect=[None, found | dict(tile_points=tiles[:8]), found]) as detect:
            retry = self.client.post(url+'/calibration/auto?reference=4')
            self.assertEqual(retry.json(), draft)
            read.assert_called_once()
            self.assertEqual([call.kwargs['dotted'] for call in detect.call_args_list], [False, False, True])
        with patch('src.web.routes.calibration.detect_grid', return_value=None) as detect:
            self.assertEqual(self.client.post(url+'/calibration/auto?dotted=false').status_code, 422)
            self.assertTrue(detect.called)
            self.assertFalse(any(call.kwargs['dotted'] for call in detect.call_args_list))
        self.assertIsNone(self.client.get(url).json()['calibration'])
        # The draft is a valid calibration when the user saves it.
        body = {k: draft[k] for k in ('points','width','height','reference','tile_points')} | dict(use_grid=False)
        self.assertEqual(self.client.put(url+'/calibration',json=body).status_code,200)
        # The test clip has no floor. A grid that cannot be fitted is refused too.
        self.assertEqual(self.client.post(url+'/calibration/auto').status_code,422)
        with patch('src.web.routes.calibration.detect_grid',return_value=found | dict(tile_points=tiles[:8])):
            self.assertEqual(self.client.post(url+'/calibration/auto').status_code,422)
        self.assertEqual(self.client.post(url+'/calibration/auto?reference=12').status_code,422)
        self.login('bobby')
        self.assertEqual(self.client.post(url+'/calibration/auto').status_code,404)

    def test_completed_calibration_does_not_wait_for_another_message(self):
        url = f'/api/videos/{self.id}'
        reads = []

        async def receive():
            # Middleware can finish delivering the body while cancellation is
            # in flight. The next read would wait for our own response.
            reads.append('receive')
            if len(reads) > 1:
                return {'type': 'http.disconnect'}
            try:
                await asyncio.wait_for(asyncio.Event().wait(), 3)
            except asyncio.CancelledError:
                return {'type': 'http.request', 'body': b''}

        with patch.object(Request, 'receive', property(lambda _: receive)):
            response = self.client.post(url + '/calibration/auto?reference=12')
        self.assertEqual(response.status_code, 422)
        self.assertEqual(len(reads), 1)
        self.assertIsNone(self.client.get(url).json()['calibration'])

    def test_leaving_automatic_calibration_stops_the_decoder(self):
        # Simulate the browser dropping a live request through the real middleware.
        url = f'/api/videos/{self.id}'
        request = self.client.build_request('POST', url + '/calibration/auto',
                                            headers={'X-RC-Setup': self.client.links[self.id].setup().version})
        scope = dict(type='http', method='POST', path=request.url.path, query_string=b'',
                     headers=[(k.lower(), v) for k, v in request.headers.raw], scheme='http', http_version='1.1',
                     client=('127.0.0.1', 5000))
        started = threading.Event()
        stopped = threading.Event()
        events = [{'type': 'http.request', 'body': b''}]

        def views(*args, cancel):
            started.set()
            if cancel.wait(3):
                stopped.set()
            return []

        async def receive():
            if events:
                return events.pop()
            await asyncio.to_thread(started.wait, 3)
            return {'type': 'http.disconnect'}

        async def send(message):
            pass

        with patch('src.web.routes.calibration.grid_views', side_effect=views):
            asyncio.run(self.client.app(scope, receive, send))
        self.assertTrue(started.is_set())
        self.assertTrue(stopped.is_set())
        self.assertIsNone(self.client.get(url).json()['calibration'])

    def test_final_frame_cannot_start_tracking(self):
        body={'frame':11,'cars':[{'id':1,'name':'Car','bbox':[40,40,20,15]}]}
        response=self.client.post(f'/api/videos/{self.id}/track',json=body)
        self.assertEqual(response.status_code,422)
        self.assertIn('earlier frame', response.json()['detail'])
        self.assertEqual(self.client.get(f'/api/videos/{self.id}/results').status_code,404)

    def test_lens_is_per_recording_and_bad_board_keeps_prior_calibration(self):
        url = f'/api/videos/{self.id}'
        lens = dict(K=[[150.,0.,80.],[0.,150.,50.],[0.,0.,1.]],D=[-.04,0.,0.,0.,0.],
                    width=160,height=100,rms=.25,views=15)
        self.assertIsNone(self.client.get(url).json()['lens'])
        def submit():
            return self.client.post(url+'/lens',files={'file':('board.avi',self.payload,'video/x-msvideo')})
        with patch('src.web.routes.recordings.calibrate_video',return_value=lens) as estimate:
            self.assertEqual(submit().json(), lens)
            self.assertEqual(estimate.call_args.args[1:],(160,100))
            self.assertFalse(estimate.call_args.args[0].exists())
        self.assertEqual(submit().status_code,422)
        self.assertEqual(self.client.get(url).json()['lens'],lens)
        self.assertEqual(self.client.delete(url+'/lens').status_code,200)
        self.assertIsNone(self.client.get(url).json()['lens'])

    def test_lens_change_resets_the_limits_in_the_same_revision(self):
        url = f'/api/videos/{self.id}'
        lens = dict(K=[[150.,0.,80.],[0.,150.,50.],[0.,0.,1.]],D=[-.04,0.,0.,0.,0.],
                    width=160,height=100,rms=.25,views=15)
        mask = dict(outer=[[0,0],[.8,0],[.8,.5],[0,.5]], holes=[])
        cal = dict(points=[[20,20],[100,20],[100,70],[20,70]], width=.8, height=.5, drive_mask=mask)
        self.client.put(url+'/calibration', json=cal).raise_for_status()
        recording = self.client.links[self.id]
        with patch('src.web.routes.recordings.calibrate_video', return_value=lens):
            changes = [lambda: self.client.post(url+'/lens', files={'file':('board.avi',self.payload,'video/x-msvideo')}),
                       lambda: self.client.delete(url+'/lens')]
            for change, expected in zip(changes, (lens, None)):
                self.client.put(url+'/calibration', json=cal).raise_for_status()
                before = recording.setup()
                stale = self.client.delete(url+'/lens', headers={'X-RC-Setup': str(before.revision - 1)})
                self.assertEqual((stale.status_code, stale.headers['X-RC-Conflict']), (409, 'setup'))
                reply = change().raise_for_status()
                saved = recording.setup()
                self.assertEqual((saved.revision, reply.headers['X-RC-Setup']), (before.revision + 1, saved.version))
                self.assertEqual(saved.lens, expected)
                self.assertEqual((saved.calibration.drive_mask, saved.calibration.limits_checked), (None, False))

    def peer_setup(self, **documents):
        # Another window commits a setup edit, which moves the revision.
        return save_setup(self.client.store, 'alice', self.id, **documents)

    def saved_calibration(self):
        calibration = self.client.links[self.id].setup().calibration
        return calibration and calibration.model_dump(mode='json')

    def limits_fixture(self):
        from src.core.drivable import DriveMask
        url = f'/api/videos/{self.id}/calibration'
        saved = Calibration(points=[[20,20],[100,20],[100,70],[20,70]],
                            width=.8, height=.5).model_dump(mode='json')
        found = DriveMask(outer=[[-.15,-.15],[1.3,-.15],[1.3,.75],[-.15,.75]])
        return url, saved, found

    def test_backfill_checks_old_calibration_once_even_when_no_limits_found(self):
        url, saved, found = self.limits_fixture()
        endpoint = url + '/backfill-limits'
        for mask in (found, None):
            with self.subTest(found=bool(mask)), patch('src.web.routes.calibration.detect_limits',
                                                       return_value=mask) as detect:
                self.peer_setup(calibration=saved)
                expected = dict(saved, limits_checked=True, drive_mask=mask and mask.model_dump(mode='json'))
                response = self.client.post(endpoint, json=saved)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), expected)
                self.assertIsNone(self.client.post(endpoint, json=expected).raise_for_status().json())
                self.assertEqual(self.saved_calibration(), expected)
                detect.assert_called_once()

    def test_backfill_skips_missing_changed_drawn_and_cleared_calibrations(self):
        url, saved, found = self.limits_fixture()

        def skip(body):
            before = self.client.links[self.id].setup()
            response = self.client.post(url + '/backfill-limits', json=body)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIsNone(response.json())
            self.assertEqual(self.client.links[self.id].setup(), before)

        with patch('src.web.routes.calibration.detect_limits') as detect:
            skip(saved)
            self.peer_setup(calibration=dict(saved, width=1.2))
            skip(saved)
            for mask in (found.model_dump(mode='json'), None):
                current = self.client.put(url, json=dict(saved, drive_mask=mask)).raise_for_status().json()
                skip(current)
                skip(saved)
            detect.assert_not_called()

    def test_backfill_and_legacy_save_reject_changes_during_detection(self):
        url, saved, found = self.limits_fixture()
        lens = dict(K=[[150.,0.,80.],[0.,150.,50.],[0.,0.,1.]], D=[-.04,0.,0.,0.,0.],
                    width=160, height=100, rms=.25, views=15)
        for method, suffix, status in [('PUT', '?auto_limits=true', 409), ('POST', '/backfill-limits', 200)]:
            for field, value in [('width', 1.2), ('finish', [[40,20],[40,70]]), ('lens', lens)]:
                with self.subTest(method=method, field=field):
                    self.peer_setup(calibration=saved, lens=None)
                    newer = saved if field == 'lens' else {**saved, field: value}

                    def update(*args):
                        # A peer commits after the old projection was read but before its mask is saved.
                        if field == 'lens':
                            self.peer_setup(lens=lens)
                        else:
                            self.peer_setup(calibration=newer)
                        return found

                    with patch('src.web.routes.calibration.detect_limits', side_effect=update) as detect:
                        response = self.client.request(method, url + suffix, json=saved)
                    self.assertEqual(response.status_code, status, response.text)
                    if method == 'POST':
                        self.assertIsNone(response.json())
                    else:
                        self.assertEqual(response.headers['X-RC-Conflict'], 'setup')
                    detect.assert_called_once()
                    self.assertEqual(self.saved_calibration(), newer)
                    self.assertEqual(self.client.links[self.id].setup().lens, lens if field == 'lens' else None)

    def overlapping_backfills(self, url, saved, outcome, during=None):
        from src.web.services.calibration_edits import CalibrationEdits
        endpoint = url + '/backfill-limits'
        entered, joined, release = threading.Event(), threading.Event(), threading.Event()
        backfill = CalibrationEdits.backfill

        def mark_joined(*args):
            outcome = backfill(*args)
            joined.set()
            return outcome

        def pause(*args):
            entered.set()
            self.assertTrue(release.wait(10))
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with patch('src.web.routes.calibration.detect_limits', side_effect=pause) as detect, \
                ThreadPoolExecutor(3) as pool:
            first = pool.submit(self.client.post, endpoint, json=saved)
            try:
                self.assertTrue(entered.wait(5))
                # The second request has joined the running check before anything else happens.
                with patch.object(CalibrationEdits, 'backfill', mark_joined):
                    second = pool.submit(self.client.post, endpoint, json=saved)
                    self.assertTrue(joined.wait(5))
                if during:
                    pool.submit(during).result(timeout=5)
            finally:
                release.set()
        self.assertEqual(detect.call_count, 1)
        return first, second

    def test_overlapping_backfills_detect_limits_once(self):
        url, saved, found = self.limits_fixture()

        def stale():
            response = self.client.post(url + '/backfill-limits', json=dict(saved, width=1.2))
            self.assertEqual(response.status_code, 200)
            self.assertIsNone(response.json())

        for mask in (found, None):
            with self.subTest(found=bool(mask)):
                self.peer_setup(calibration=saved)
                expected = dict(saved, limits_checked=True, drive_mask=mask and mask.model_dump(mode='json'))
                for request in self.overlapping_backfills(url, saved, mask, stale):
                    response = request.result(timeout=5)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json(), expected)
                self.assertEqual(self.saved_calibration(), expected)

    def test_explicit_clear_supersedes_both_backfills(self):
        url, saved, found = self.limits_fixture()
        self.peer_setup(calibration=saved)

        def clear():
            self.client.put(url, json=dict(saved, drive_mask=None)).raise_for_status()

        for request in self.overlapping_backfills(url, saved, found, clear):
            response = request.result(timeout=5)
            self.assertEqual(response.status_code, 200)
            self.assertIsNone(response.json())
        self.assertEqual(self.saved_calibration(), dict(saved, limits_checked=True))

    def test_failed_backfill_releases_waiters_and_allows_retry(self):
        url, saved, found = self.limits_fixture()
        self.peer_setup(calibration=saved)
        first, second = self.overlapping_backfills(url, saved, RuntimeError('detector failed'))
        with self.assertRaisesRegex(RuntimeError, 'detector failed'):
            first.result(timeout=5)
        error = second.exception(timeout=5)
        if error is None:
            self.assertIsNone(second.result().json())
        else:
            self.assertIsInstance(error, RuntimeError)
            self.assertIn('detector failed', str(error))
        self.assertEqual(self.saved_calibration(), saved)
        with patch('src.web.routes.calibration.detect_limits', return_value=found) as retry:
            result = self.client.post(url + '/backfill-limits', json=saved).raise_for_status()
            self.assertEqual(result.json()['drive_mask'], found.model_dump(mode='json'))
            retry.assert_called_once()

    def test_backfill_yields_to_explicit_projection_save_even_if_it_finishes_first(self):
        url, saved, found = self.limits_fixture()
        self.peer_setup(calibration=saved)
        entered = [threading.Event(), threading.Event()]
        release = [threading.Event(), threading.Event()]

        def pause(*args):
            index = 1 if entered[0].is_set() else 0
            entered[index].set()
            self.assertTrue(release[index].wait(10))
            return None if index else found

        with patch('src.web.routes.calibration.detect_limits', side_effect=pause), ThreadPoolExecutor(2) as pool:
            reading = pool.submit(self.client.post, url + '/backfill-limits', json=saved)
            try:
                self.assertTrue(entered[0].wait(5))
                writing = pool.submit(self.client.put, url + '?auto_limits=true', json=dict(saved, width=1.2))
                self.assertTrue(entered[1].wait(5))
                release[0].set()
                skipped = reading.result(timeout=5)
                interim = self.saved_calibration()
            finally:
                for event in release:
                    event.set()
            updated = writing.result(timeout=5)
        self.assertEqual((skipped.status_code, updated.status_code), (200, 200))
        self.assertIsNone(skipped.json())
        self.assertEqual(interim, saved)
        self.assertEqual(updated.json(), dict(saved, width=1.2, limits_checked=True))
        self.assertEqual(self.saved_calibration(), updated.json())

    def test_detect_limits_on_first_save_and_preview_without_overwriting(self):
        from src.core.drivable import DriveMask
        url = f'/api/videos/{self.id}'
        cal = dict(points=[[20,20],[100,20],[100,70],[20,70]], width=.8, height=.5)
        first = DriveMask(outer=[[-.15,-.15],[1.3,-.15],[1.3,.75],[-.15,.75]])
        auto = url + '/calibration?auto_limits=true'
        with patch('src.web.routes.calibration.detect_limits', return_value=first):
            saved = self.client.put(auto, json=cal).json()
        self.assertEqual(saved['drive_mask'], first.model_dump(mode='json'))
        manual = dict(outer=[[0,0],[.8,0],[.8,.5],[0,.5]], holes=[])
        self.client.put(url+'/calibration', json=dict(cal, drive_mask=manual)).raise_for_status()
        with patch('src.web.routes.calibration.detect_limits', return_value=first):
            view = self.client.get(url+'/limits?detect=true').json()
            self.assertEqual(view['suggestedLimits'], saved['drive_mask'])
            for point in first.outer:
                for n, dimension in enumerate(('width', 'height')):
                    pixel = (point[n] - view['maskOrigin'][n]) * view['ppm']
                    self.assertTrue(0 <= pixel < view[dimension])
            # A driver can only extend the outline over floor that the editor shows.
            low = np.asarray(view['maskOrigin'])
            high = low + np.divide([view['width'], view['height']], view['ppm'])
            self.assertTrue((low <= np.min(first.outer, axis=0) - 1).all())
            self.assertTrue((high >= np.max(first.outer, axis=0) + 1).all())
            self.assertEqual(self.client.get(url).json()['calibration']['drive_mask'], manual)
            self.assertEqual(self.client.put(auto, json=cal).json()['drive_mask'], manual)
            removed = self.client.put(url+'/calibration', json=dict(cal, drive_mask=None)).json()
            self.assertIsNone(removed['drive_mask'])
            self.assertIsNone(self.client.put(auto, json=cal).json()['drive_mask'])

    def test_detect_limits_once_for_calibrations_saved_before_detection(self):
        from src.core.drivable import DriveMask
        url = f'/api/videos/{self.id}'
        cal = dict(points=[[20,20],[100,20],[100,70],[20,70]], width=.8, height=.5)
        auto = url + '/calibration?auto_limits=true'
        found = DriveMask(outer=[[-.15,-.15],[1.3,-.15],[1.3,.75],[-.15,.75]])
        self.client.put(url+'/calibration', json=cal).raise_for_status()
        # A calibration from 0.4.4 has neither limits nor the checked flag.
        legacy = self.saved_calibration()
        legacy.pop('limits_checked')
        self.peer_setup(calibration=legacy)
        self.assertFalse(self.client.get(url).json()['calibration']['limits_checked'])
        with patch('src.web.routes.calibration.detect_limits', return_value=found) as detect:
            saved = self.client.put(auto, json=cal).json()
            self.assertEqual(saved['drive_mask'], found.model_dump(mode='json'))
            self.assertTrue(saved['limits_checked'])
            # The driver clears the limits. Later saves never detect them again.
            cleared = self.client.put(url+'/calibration', json=dict(saved, drive_mask=None)).json()
            self.assertIsNone(cleared['drive_mask'])
            self.assertIsNone(self.client.put(auto, json=cleared).json()['drive_mask'])
            self.assertEqual(detect.call_count, 1)
            # A new projection invalidates the decision and detects again.
            moved = self.client.put(auto, json=dict(cleared, width=1)).json()
            self.assertEqual(moved['drive_mask'], found.model_dump(mode='json'))
            self.assertEqual(detect.call_count, 2)
        with patch('src.web.routes.calibration.detect_limits', return_value=None) as detect:
            # Nothing found is also a decision. Opening the recording again does not retry.
            missing = self.client.put(url+'/calibration', json=dict(moved, drive_mask=None, width=.8)).json()
            missing['limits_checked'] = False
            self.peer_setup(calibration=missing)
            first = self.client.put(auto, json=missing).json()
            self.assertIsNone(first['drive_mask'])
            self.assertTrue(first['limits_checked'])
            self.client.put(auto, json=first).raise_for_status()
            self.assertEqual(detect.call_count, 1)

    def test_boundary_failure_does_not_block_mapping(self):
        url = f'/api/videos/{self.id}'
        cal = dict(points=[[0,0],[100,0],[100,80],[0,80]], width=1, height=.8)
        with patch('src.web.routes.calibration.detect_limits', side_effect=ValueError('no mat')):
            result = self.client.put(url+'/calibration?auto_limits=true', json=cal)
            self.assertEqual(result.status_code, 200)
            self.assertIsNone(result.json()['drive_mask'])
            self.assertIsNone(self.client.get(url+'/limits?detect=true').json()['suggestedLimits'])

    def test_mask_before_tracking_and_device_and_search(self):
        url = f'/api/videos/{self.id}'
        with patch("src.web.api.probe_device", return_value={"recommended":"cuda"}):
            self.assertEqual(self.client.get("/api/device").json()["recommended"], "cuda")
        self.assertEqual(self.client.get(url+"/limits").status_code,422)
        cal={'points':[[0,0],[100,0],[100,80],[0,80]],'width':1,'height':.8}
        self.assertEqual(self.client.put(url+"/calibration",json=cal).status_code,200)
        preview=self.client.get(url+"/limits")
        self.assertEqual(preview.status_code,200,preview.text[:100])
        self.assertEqual(len(preview.json()["maskOrigin"]),2)
        cal["drive_mask"]={"outer":[[0,0],[1,0],[1,.8],[0,.8]],"holes":[]}
        self.assertTrue(self.client.put(url+"/calibration",json=cal).json()["drive_mask"])
        with patch('src.web.routes.tracking.available', return_value=True), patch('src.web.routes.tracking.find_cars') as search:
            search.return_value=dict(candidates=[],device="cpu",fallback=False)
            self.assertEqual(self.client.post(url+"/find?frame=1&device=cpu").status_code,200)
            self.assertEqual(search.call_args.args[2],"cpu")
            self.assertIsNotNone(search.call_args.args[3])
            self.assertEqual(self.client.post(url+"/find?frame=11").status_code,422)
            self.assertEqual(self.client.post(url+"/find?frame=0&device=invalid").status_code,422)
        # Changing the finish line alone must preserve metric limits.
        cal["finish"]=[[21,38],[22,55]]
        self.assertTrue(self.client.put(url+"/calibration",json=cal).json()["drive_mask"])
        cal["width"]=2
        self.assertIsNone(self.client.put(url+"/calibration",json=cal).json()["drive_mask"])
        self.assertFalse(self.client.get(url).json()["tracked"])

    def wait_for_job(self, reply):
        self.assertEqual(reply.status_code, 200, reply.text[:160])
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            job = self.client.get('/api/jobs/' + reply.json()['id']).json()
            if job['status'] not in ('queued', 'running'):
                return job
            time.sleep(.025)
        self.fail(f'Job did not finish: {job}')

    def wait_for_result(self, reply):
        job = self.wait_for_job(reply)
        self.assertEqual(job['status'], 'done', job)
        return self.client.get(f'/api/videos/{self.id}/results').json()

    def test_a_report_names_the_limits_that_its_tracking_used(self):
        url = f'/api/videos/{self.id}'
        body = dict(frame=2, end_frame=9, cars=[dict(id=1, name='A', bbox=[24, 40, 20, 15])])
        self.assertIsNone(self.wait_for_result(self.client.post(url + '/track', json=body))['limits'])
        cal = dict(points=[[0, 0], [100, 0], [100, 80], [0, 80]], width=1, height=.8)
        narrow = dict(outer=[[0, 0], [20, 0], [20, 30], [0, 30]], holes=[])
        wide = dict(narrow, outer=[[0, 0], [20, 0], [20, 30], [0, 29]])
        self.client.put(url + '/calibration', json=dict(cal, drive_mask=narrow)).raise_for_status()
        report = self.wait_for_result(self.client.post(url + '/track', json=body))
        self.assertEqual(report['limits'], report['calibration']['drive_mask'])
        self.client.put(url + '/calibration', json=dict(cal, drive_mask=wide)).raise_for_status()
        current = self.client.get(url + '/results').json()
        self.assertEqual((current['limits'], current['calibration']['drive_mask']), (narrow, wide))
        # A gap scan and a correction keep positions that the old limits decided.
        self.assertEqual(self.wait_for_result(self.client.post(url + '/recover', json=dict(
            rf_detr=False, bidirectional=True)))['limits'], narrow)
        corrected = dict(id=1, name='A', bbox=[30, 40, 20, 15])
        self.assertEqual(self.wait_for_result(self.client.post(url + '/track', json=dict(
            frame=5, end_frame=9, cars=[corrected], keep_prefix=True)))['limits'], narrow)
        self.assertEqual(self.wait_for_result(self.client.post(url + '/track', json=body))['limits'], wide)

    def test_job_visibility_and_cancellation_before_publication(self):
        url = f'/api/videos/{self.id}'
        body = dict(frame=2, cars=[dict(id=1, name='A', bbox=[24, 40, 20, 15])])
        self.wait_for_result(self.client.post(url + '/track', json=body))
        recording = self.client.links[self.id]
        before = recording.tracks_version(), self.client.get(url + '/results').content
        self.login('bobby')
        other = self.client.post('/api/videos', files={'file': ('other.avi', self.payload)})
        other_url = '/api/videos/' + self.client.import_run(other.json()['id'])
        self.assertEqual(self.wait_for_job(self.client.post(other_url + '/track', json=body))['status'], 'done')
        self.login('alice')
        entered, release = threading.Event(), threading.Event()

        def pause(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(10))

        with patch('src.web.services.tracking_jobs.review_gaps', pause):
            reply = self.client.post(url + '/track', json=dict(body, end_frame=8))
            try:
                self.assertTrue(entered.wait(10))
                job_url = '/api/jobs/' + reply.json()['id']
                source = self.client.links[self.id].source
                fields = {'id', 'session_id', 'run_id', 'video_id', 'status', 'message', 'progress'}
                job = self.client.get(job_url).raise_for_status().json()
                for snapshot in (reply.json(), job):
                    self.assertEqual(set(snapshot), fields)
                    self.assertEqual((snapshot['session_id'], snapshot['run_id'], snapshot['video_id']),
                                     (source.session_id, source.run_id, self.id))
                self.assertEqual(self.client.get('/api/jobs').json(), [job])
                self.assertEqual(self.client.patch(url + '/cars/1', json={'name': 'Busy'}).status_code, 409)
                self.login('bobby')
                self.assertEqual(self.client.get('/api/jobs').json(), [])
                for denied in (self.client.get(job_url), self.client.post(job_url + '/cancel')):
                    self.assertEqual(denied.status_code, 404)
                    self.assertEqual(denied.json(), {'detail': 'Job not found.'})
                conflict = self.client.post(other_url + '/track', json=body)
                self.assertEqual(conflict.status_code, 409)
                self.assertEqual(conflict.json()['detail'], 'Another tracking job is running. Wait or cancel it first.')
                with patch('src.web.routes.tracking.available', return_value=True):
                    scan = self.client.post(other_url + '/find?frame=2')
                self.assertEqual(scan.status_code, 409)
                self.assertEqual(scan.json()['detail'], 'Finish the current tracking run first.')
                self.assertEqual(self.client.patch(other_url + '/cars/1', json={'name': 'B'}).status_code, 200)
                self.login('alice')
                self.assertEqual(self.client.post(job_url + '/cancel').json(), job)
            finally:
                release.set()
            self.assertEqual(self.wait_for_job(reply)['status'], 'cancelled')
        self.assertEqual(self.client.get('/api/jobs').json(), [])
        self.assertEqual((recording.tracks_version(), self.client.get(url + '/results').content), before)
        self.assertEqual(list(recording.folder.glob('tracks-*.json')), [recording.tracks_file(before[0])])
        self.wait_for_result(self.client.post(url + '/track', json=body))
        self.assertEqual(self.client.get(job_url).json()['status'], 'cancelled')

    def test_tracking_waits_for_frame_detection_on_the_same_worker(self):
        url = f'/api/videos/{self.id}'
        body = dict(frame=2, cars=[dict(id=1, name='A', bbox=[24, 40, 20, 15])])
        entered, release = threading.Event(), threading.Event()

        def scan(*args):
            entered.set()
            self.assertTrue(release.wait(10))
            return {'candidates': []}

        with (
            patch('src.web.routes.tracking.available', return_value=True),
            patch('src.web.routes.tracking.find_cars', scan),
            ThreadPoolExecutor(1) as pool,
        ):
            finding = pool.submit(self.client.post, url + '/find?frame=2')
            try:
                self.assertTrue(entered.wait(10))
                self.assertEqual(self.client.get('/api/jobs').json(), [])
                reply = self.client.post(url + '/track', json=body)
                self.assertEqual(reply.json()['status'], 'queued')
                self.assertEqual(self.client.get('/api/jobs').json(), [reply.json()])
            finally:
                release.set()
            self.assertEqual(finding.result(timeout=10).json(), {'candidates': []})
        self.wait_for_result(reply)

    def test_worker_failure_reaches_the_owner(self):
        url = f'/api/videos/{self.id}'
        body = dict(frame=2, cars=[dict(id=1, name='A', bbox=[24, 40, 20, 15])])
        with patch('src.web.services.tracking_jobs.read_frames', side_effect=ValueError('Decode failed')):
            job = self.wait_for_job(self.client.post(url + '/track', json=body))
        self.assertEqual((job['status'], job['message']), ('error', 'Decode failed'))
        self.assertEqual(self.client.get('/api/jobs').json(), [])
        self.wait_for_result(self.client.post(url + '/track', json=body))
        self.assertEqual(self.client.get('/api/jobs/' + job['id']).json(), job)

    def test_terminal_status_survives_another_owner_and_a_late_cancel(self):
        url = f'/api/videos/{self.id}'
        body = dict(frame=2, cars=[dict(id=1, name='A', bbox=[24, 40, 20, 15])])
        done = self.wait_for_job(self.client.post(url + '/track', json=body))
        self.assertEqual(done['status'], 'done')
        old = '/api/jobs/' + done['id']
        self.login('bobby')
        other = self.client.post('/api/videos', files={'file': ('second.avi', self.payload)})
        other_url = '/api/videos/' + self.client.import_run(other.json()['id'])
        result = self.wait_for_job(self.client.post(other_url + '/track', json=body))
        self.assertEqual(result['status'], 'done')
        self.assertEqual(self.client.get(old).status_code, 404)
        self.assertEqual(self.client.post(old + '/cancel').status_code, 404)
        self.login('alice')
        self.assertEqual(self.client.get(old).json(), done)
        self.assertEqual(self.client.get('/api/jobs/' + result['id']).status_code, 404)
        entered, release = threading.Event(), threading.Event()

        def pause(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(10))

        with patch('src.web.services.tracking_jobs.review_gaps', pause):
            retry = self.client.post(url + '/track', json=dict(body, end_frame=8))
            try:
                self.assertTrue(entered.wait(10))
                self.assertEqual(self.client.post(old + '/cancel').json(), done)
                self.assertEqual([j['id'] for j in self.client.get('/api/jobs').json()], [retry.json()['id']])
            finally:
                release.set()
            self.assertEqual(self.wait_for_job(retry)['status'], 'done')
        self.assertEqual(self.client.get(old).json()['conflict'], 'tracks')
        self.assertEqual(self.client.get(url + '/results').json()['end_frame'], 8)
        self.assertEqual(self.client.get('/api/jobs').json(), [])

    def test_job_retention_is_bounded_and_polling_does_not_extend_it(self):
        from src.web.services import tracking_jobs

        url = f'/api/videos/{self.id}/track'
        body = dict(frame=2, cars=[dict(id=1, name='A', bbox=[24, 40, 20, 15])])
        with patch.object(tracking_jobs, '_HISTORY_LIMIT', 2):
            jobs = [self.wait_for_job(self.client.post(url, json=body)) for _ in range(3)]
            self.assertEqual([j['status'] for j in jobs], ['done'] * 3)
            first, second, latest = ['/api/jobs/' + j['id'] for j in jobs]
            self.assertEqual(self.client.get(first).status_code, 404)
            # A replaced publication cannot complete a stale window's request.
            stale = self.client.get(second).raise_for_status().json()
            self.assertEqual((stale['status'], stale['conflict']), ('error', 'tracks'))
            self.assertEqual(self.client.post(latest + '/cancel').json(), jobs[-1])
            self.assertEqual(self.wait_for_job(self.client.post(url, json=body))['status'], 'done')
            self.assertEqual(self.client.get(second).status_code, 404)
            self.assertEqual(self.client.get(latest).json()['conflict'], 'tracks')

    def test_failed_publication_preserves_the_previous_analysis_and_allows_retry(self):
        url = f'/api/videos/{self.id}'
        body = dict(frame=2, cars=[dict(id=1, name='A', bbox=[24, 40, 20, 15])])
        recording = self.client.links[self.id]
        self.wait_for_result(self.client.post(url + '/track', json=dict(body, end_frame=7)))
        first = recording.tracks_version()
        self.wait_for_result(self.client.post(url + '/track', json=dict(body, end_frame=8)))
        second = recording.tracks_version()
        self.assertNotEqual(first, second)
        report = self.client.get(url + '/results').content
        saved = [recording.tracks_file(second)]
        self.assertEqual(list(recording.folder.glob('tracks-*.json')), saved)
        samples = saved[0].read_bytes()
        opened = Path.open

        def full_disk(path, mode='r', *args, **kwargs):
            if 'x' in mode and path.name.startswith('tracks-'):
                raise OSError('Cannot publish result')
            return opened(path, mode, *args, **kwargs)

        def rejected(message):
            for action, options in (('/track', body), ('/recover', {'rf_detr': False})):
                job = self.wait_for_job(self.client.post(url + action, json=options))
                self.assertEqual((job['status'], job['message']), ('error', message))
                self.assertEqual(recording.tracks_version(), second)
                self.assertEqual(self.client.get(url + '/results').content, report)
                self.assertEqual(list(recording.folder.glob('tracks-*.json')), saved)
                self.assertEqual(saved[0].read_bytes(), samples)

        with patch.object(Path, 'open', full_disk):
            rejected('Cannot publish result')
        # The samples are written but the catalogue refuses the new analysis.
        with closing(sqlite3.connect(recording.catalogue.path)) as db:
            with db:
                db.execute("""CREATE TRIGGER fail BEFORE INSERT ON analysis
                              BEGIN SELECT RAISE(ABORT, 'disk full'); END""")
            rejected('Could not access the activity library.')
            with db:
                db.execute('DROP TRIGGER fail')
        result = self.wait_for_result(self.client.post(url + '/track', json=body))
        self.assertEqual(result['end_frame'], 11)
        self.assertNotEqual(recording.tracks_version(), second)
        self.assertEqual(list(recording.folder.glob('tracks-*.json')),
                         [recording.tracks_file(recording.tracks_version())])

    def test_analysis_range_is_inclusive_and_keeps_source_times(self):
        from src.core.frame_reader import read_frames
        url = f'/api/videos/{self.id}'
        car = dict(id=1, name="A", bbox=[26,40,20,15])
        body = dict(frame=3, end_frame=8, cars=[car])
        for end in (-1, 0, 2, 3, 12, 4.5, True):
            response = self.client.post(url+'/track', json=body | dict(end_frame=end))
            self.assertEqual(response.status_code, 422, end)
        cal = dict(points=[[0,0],[100,0],[100,80],[0,80]], width=1, height=.8,
                   reference=0, finish=[[10,30],[10,70]], finish_reference=10)
        self.assertEqual(self.client.put(url+'/calibration', json=cal).status_code, 200)
        with patch('src.web.services.tracking_jobs.read_frames', wraps=read_frames) as read:
            result = self.wait_for_result(self.client.post(url+'/track', json=body))
        self.assertEqual([list(map(int, c.args[1])) for c in read.call_args_list], [list(range(3,9))])
        self.assertEqual((result['start_frame'], result['end_frame']), (3,8))
        self.assertEqual(result['video']['frames'], 12)
        self.assertEqual(result['bird']['total'], 6)
        self.assertEqual(len(result['bird']['finish']), 2)
        self.assertEqual([s['frame'] for s in result['cars'][0]['samples']], list(range(3,9)))
        table = self.client.get(url+'/export/csv')
        rows = list(csv.DictReader(io.StringIO(table.text)))
        self.assertEqual([int(row['frame']) for row in rows], list(range(3,9)))
        self.assertEqual([float(row['time_s']) for row in rows], [i/20 for i in range(3,9)])
        self.assertEqual(self.client.get(url+'/export/json').json()['end_frame'], 8)
        self.assertEqual(self.client.get(url+'/frames/11').status_code, 200)

    def test_resume_preserves_range_and_new_run_drops_prefix(self):
        url = f'/api/videos/{self.id}/track'
        def run(first, **settings):
            car = dict(id=1, name='A', bbox=[20+2*first,40,20,15])
            return self.client.post(url, json=dict(frame=first, cars=[car], **settings))
        self.wait_for_result(run(2, end_frame=9))
        for first, last in [(2,9), (9,9), (10,11), (5,11)]:
            self.assertEqual(run(first,end_frame=last,keep_prefix=True).status_code, 422)
        other = dict(id=2, name='B', bbox=[30, 40, 20, 15])
        wrong = self.client.post(url, json=dict(frame=5, cars=[other], keep_prefix=True))
        self.assertEqual(wrong.status_code, 422, wrong.text)
        self.assertEqual(self.client.get(f'/api/videos/{self.id}/results').json()['cars'][0]['name'], 'A')
        renamed = dict(other, id=1, name='Corrected car')
        corrected = self.wait_for_result(self.client.post(url, json=dict(
            frame=5, cars=[renamed], keep_prefix=True)))
        self.assertEqual(corrected['cars'][0]['name'], 'Corrected car')
        self.assertEqual((corrected['start_frame'], corrected['end_frame']), (2,9))
        self.assertEqual(corrected['corrected_frame'], 5)
        self.assertEqual([r['frame'] for r in corrected['cars'][0]['samples']], list(range(2,10)))
        fresh = self.wait_for_result(run(7, end_frame=8))
        self.assertEqual([r['frame'] for r in fresh['cars'][0]['samples']], [7,8])
        self.assertNotIn('corrected_frame', fresh)

    def test_detection_background_stays_in_selected_range(self):
        from src.web.services.media import read_frame
        url = f'/api/videos/{self.id}/find?start_frame=4&end_frame=7&frame='
        with patch('src.web.routes.tracking.available', return_value=True), patch('src.web.routes.tracking.find_cars', return_value={}), \
                patch('src.web.services.media.read_frame', wraps=read_frame) as read:
            for frame in (3, 7, 10):
                self.assertEqual(self.client.post(url+str(frame)).status_code, 422)
            self.assertEqual(self.client.post(url+'4').status_code, 200)
            self.assertEqual([call.args[1] for call in read.call_args_list], [4,5,7])

    def test_joint_engine_and_cpu_rescan(self):
        url = f'/api/videos/{self.id}'
        wait = self.wait_for_result
        cars=[dict(id=1,name="A",bbox=[20,40,20,15]),dict(id=2,name="B",bbox=[102,55,18,14])]
        duplicates = [cars[0], dict(cars[1], bbox=[21,41,18,13])]
        self.assertEqual(self.client.post(url+'/track',json=dict(frame=0,cars=duplicates)).status_code,422)
        data=wait(self.client.post(url+'/track',json=dict(frame=0,cars=cars,rf_detr=False)))
        self.assertEqual(data['engine'],'joint')
        self.assertEqual([len(c["samples"]) for c in data['cars']],[12,12])
        self.assertIn('low',data['association'])
        reid = data['association']['reid']
        self.assertEqual(reid['model'], 'kernel_ridge')
        self.assertEqual(len(reid['views']), 2)
        self.assertTrue(all(1 <= count <= 8 for count in reid['views']))
        self.assertEqual(reid['reidentified'], sum(s.get('reidentified', False)
                                                  for car in data['cars'] for s in car['samples']))
        data=wait(self.client.post(url+'/recover',json=dict(device="cpu",rf_detr=False,bidirectional=True)))
        self.assertIn('bidirectional',data)
        data=wait(self.client.post(url+'/track',json=dict(frame=4,end_frame=8,cars=cars)))
        self.assertEqual(data['engine'], 'joint')
        rescanned=wait(self.client.post(url+'/recover',json=dict(rf_detr=False,bidirectional=True)))
        for car in rescanned['cars']:
            self.assertEqual([s['frame'] for s in car['samples']],list(range(4,9)))
        self.assertEqual(self.client.post(url+'/recover',json=dict(rf_detr=False,bidirectional=False)).status_code,422)

    def test_traffic_uses_neighbors_without_exporting_extra_cars(self):
        source = self.root/'grid.avi'
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 30, (400, 200))
        for n in range(32):
            image = np.full((200,400,3), 42, np.uint8)
            for x, y in [(60, 70), (100, 100), (140, 130)]:
                x += n*5
                image[y:y+12, x:x+20] = 220
            writer.write(image)
        writer.release()
        response = self.client.post('/api/videos', files={'file':('grid.avi',source.read_bytes(),'video/x-msvideo')})
        self.assertEqual(response.status_code, 200)
        self.id = self.client.import_run(response.json()['id'])
        url = f'/api/videos/{self.id}/track'
        cars = [dict(id=4, name='White', bbox=[70,70,20,12]), dict(id=2, name='Silver', bbox=[110,100,20,12])]
        for count in (1, 2):
            request = dict(frame=2, end_frame=30, cars=cars[:count], rf_detr=False, bidirectional=False)
            result = self.wait_for_result(self.client.post(url, json=request))
            self.assertEqual(result['engine'], 'traffic')
            self.assertEqual('reid' in result['association'], count > 1)
            self.assertEqual(result['association'].get('appearance_status'), 'short' if count > 1 else None)
            self.assertEqual([c['id'] for c in result['cars']], [4, 2][:count])
            self.assertEqual(result['cars'][0]['samples'][-1]['frame'], 30)
            self.assertAlmostEqual(result['cars'][0]['samples'][-1]['x'], 220, delta=2)
        request['learn_appearance'] = False
        result = self.wait_for_result(self.client.post(url, json=request))
        self.assertEqual(result['association']['appearance_status'], 'off')
        self.assertNotIn('appearance_returns', result['association'])

    def test_car_cannot_be_renamed_before_tracking(self):
        response = self.client.patch(f'/api/videos/{self.id}/cars/4', json=dict(name='Red'))
        self.assertEqual(response.status_code, 404, response.text)

    def test_names_persist_without_retracking_or_reordering_cars(self):
        url = f'/api/videos/{self.id}'
        cars = [dict(id=4, name='  赤兔  ', bbox=[20,40,20,15]),
                dict(id=2, name='White', bbox=[102,55,18,14])]
        rename = url + '/cars/4'
        before = self.wait_for_result(self.client.post(url+'/track', json=dict(frame=0,end_frame=7,cars=cars)))
        self.assertEqual(before['cars'][0]['name'], '赤兔')
        for invalid in ('', '   ', 'x'*41, 'a\nb'):
            self.assertEqual(self.client.patch(rename, json=dict(name=invalid)).status_code, 422)
        self.assertEqual(self.client.patch(url+'/cars/3', json=dict(name='Red')).status_code, 404)
        name = '红色 86, Team A'
        response = self.client.patch(rename, json=dict(name=' '+name+' '))
        self.assertEqual(response.json(), dict(id=4, name=name))
        before['cars'][0]['name'] = name
        self.assertEqual(self.client.get(url+'/results').json(), before)
        self.assertEqual(self.client.get(url+'/export/json').json(), before)
        rows = list(csv.DictReader(io.StringIO(self.client.get(url+'/export/csv').text)))
        self.assertEqual([r['car_name'] for r in rows], [name]*8 + ['White']*8)
        self.assertEqual(self.client.patch(rename, json=dict(name='=1+2')).status_code, 200)
        row = next(csv.DictReader(io.StringIO(self.client.get(url+'/export/csv').text)))
        self.assertEqual(row['car_name'], "'=1+2")
        self.login('bobby')
        self.assertEqual(self.client.patch(rename, json=dict(name='Other')).status_code, 404)

    def test_real_tracking_from_nonzero_frame_and_download(self):
        cal={'points':[[0,0],[100,0],[100,80],[0,80]],'width':1,'height':.8}
        self.assertEqual(self.client.put(f'/api/videos/{self.id}/calibration',json=cal).status_code,200)
        response=self.client.post(f'/api/videos/{self.id}/track',json={'frame':2,'cars':[{'id':1,'name':'Car','bbox':[24,40,20,15]}]})
        self.assertEqual(response.status_code,200,response.text)
        jid=response.json()['id']
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            job=self.client.get('/api/jobs/'+jid).json()
            if job['status'] not in ('running','queued'):break
            time.sleep(.05)
        self.assertEqual(job['status'],'done',job)
        result=self.client.get(f'/api/videos/{self.id}/results').json()
        samples=result['cars'][0]['samples']
        self.assertEqual([s['frame'] for s in samples],list(range(2,12)))
        self.assertTrue(any(s['speed'] is not None for s in samples))
        export=self.client.get(f'/api/videos/{self.id}/export/csv')
        self.assertIn('attachment',export.headers['content-disposition'])
        self.assertIn('observed',export.text)
        self.assertIn('accel_m_s2,phase',export.text)
        self.assertIn('g_long,g_lat,g_total,turn_rate_dps', export.text)
        self.assertIsNone(samples[0]['g_total'])
        image = result['bird']['image']
        self.assertEqual(self.client.get(image).headers['content-type'],'image/jpeg')
        self.assertEqual(self.client.get(f'/api/videos/{self.id}/export/json').json()['bird'],result['bird'])
        self.login('bobby')
        self.assertEqual(self.client.get(image).status_code,404)
        self.assertEqual(self.client.get('/api/jobs/'+jid).status_code,404)

    def test_correcting_one_car_preserves_prefix_and_starts_new_speed_window(self):
        url = '/api/videos/'+self.id
        cal={'points':[[0,0],[100,0],[100,80],[0,80]],'width':1,'height':.8}
        self.assertEqual(self.client.put(url+'/calibration',json=cal).status_code,200)
        def track(frame,keep):
            body={'frame':frame,'cars':[{'id':1,'name':'Car','bbox':[20+2*frame,40,20,15]}],
                  'keep_prefix':keep}
            job=self.client.post(url+'/track',json=body).json()
            limit=time.monotonic()+12
            while time.monotonic()<limit and job['status'] in ('queued','running'):
                time.sleep(.025)
                job=self.client.get('/api/jobs/'+job['id']).json()
            self.assertEqual(job['status'],'done',job)
            return self.client.get(url+'/results').json()
        first=track(2,False)
        corrected=track(7,True)
        samples=corrected['cars'][0]['samples']
        self.assertEqual(first['cars'][0]['samples'][:5],samples[:5])
        self.assertEqual(list(range(2,12)),[row['frame'] for row in samples])
        self.assertEqual(samples[5]['state'],'corrected')
        self.assertIsNone(samples[5]['speed'])
        self.assertEqual(corrected['start_frame'],2)

    def test_frame_registration_reports_progress_and_stops_on_cancel(self):
        url = f'/api/videos/{self.id}'
        ring = [[0, 0], [1, 0], [1, .8], [0, .8]]
        cal = dict(points=[[0, 0], [100, 0], [100, 80], [0, 80]], width=1, height=.8,
                   drive_mask=dict(outer=ring, holes=[]))
        self.client.put(url + '/calibration', json=cal).raise_for_status()
        halfway, release = threading.Event(), threading.Event()

        def register(path, reference, anchors, *, progress, **options):
            progress(.5)
            halfway.set()
            self.assertTrue(release.wait(5))
            progress(.75)
            self.fail('Registration continued after the job was cancelled')

        body = dict(frame=0, cars=[dict(id=1, name='Car', bbox=[20, 40, 20, 15])])
        with patch('src.core.bird.align_frames', side_effect=register):
            job = self.client.post(url + '/track', json=body).raise_for_status()
            job_url = '/api/jobs/' + job.json()['id']
            try:
                self.assertTrue(halfway.wait(5))
                running = self.client.get(job_url).json()
                self.assertEqual(running['message'], 'Matching each frame to the track map')
                self.assertAlmostEqual(running['progress'], .175)
                self.client.post(job_url + '/cancel').raise_for_status()
            finally:
                release.set()
            self.assertEqual(self.wait_for_job(job)['status'], 'cancelled')
        self.assertEqual(self.client.get(url + '/results').status_code, 404)

    def test_cancel_does_not_publish_partial_results(self):
        started, release = threading.Event(), threading.Event()
        class PausedTracker:
            def __init__(self, *args):
                self.initial_sample = HybridTrackSample(0, (30, 45), (20,40,20,15), 'initialized')
            def update(self, image, index):
                started.set()
                release.wait(5)
                return HybridTrackSample(index, (30,45), (20,40,20,15), 'tracked')
        with patch('src.core.tracker_factory.HybridSingleObjectTracker', PausedTracker):
            response = self.client.post(f'/api/videos/{self.id}/track', json={'frame':0,'cars':[{'id':1,'name':'Car','bbox':[20,40,20,15]}]})
            self.assertEqual(response.status_code,200,response.text)
            jid = response.json()['id']
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(self.client.patch(f'/api/videos/{self.id}/cars/1',
                                                   json=dict(name='Busy')).status_code,409)
                self.assertEqual(self.client.post('/api/jobs/'+jid+'/cancel').status_code,200)
            finally:
                release.set()
            deadline=time.monotonic()+5
            while time.monotonic()<deadline:
                job=self.client.get('/api/jobs/'+jid).json()
                if job['status']=='cancelled':break
                time.sleep(.02)
            self.assertEqual(job['status'],'cancelled')
            self.assertEqual(self.client.get(f'/api/videos/{self.id}/results').status_code,404)

class MeasurementTests(unittest.TestCase):
    def test_projection_and_retry_keep_raw_recovery_coordinates(self):
        cal = Calibration(points=[(0,0),(100,0),(100,100),(0,100)], width=1, height=1)
        sample = dict(frame=2, x=10, y=30, observed=True, recovery=dict(x=11, y=31))
        raw = dict(video=dict(fps=30), cars=[dict(id=1, samples=[sample])])
        projected = analyse(raw, cal)['cars'][0]['samples'][0]
        retry = analyse(raw, None)['cars'][0]['samples'][0]
        self.assertIsNone(retry['recovery']['world'])
        delta = np.subtract(projected['recovery']['world'], projected['world'])
        np.testing.assert_allclose(delta, [.01, .01])
        self.assertNotIn('world', sample['recovery'])
        self.assertNotIn('accel', sample)
        self.assertNotIn('stats', raw['cars'][0])

    def test_speed_units_and_occlusion_gaps(self):
        cal=Calibration(points=[(0,0),(100,0),(100,100),(0,100)],width=1,height=1)
        result={'video':{'fps':10},'cars':[{'id':1,'samples':[dict(frame=i,x=i*10,y=30,observed=i!=2) for i in range(5)]}]}
        rows=analyse(result,cal)['cars'][0]['samples']
        self.assertAlmostEqual(rows[1]['speed'],3.6,places=5)
        self.assertIsNone(rows[2]['speed'])
        self.assertIsNone(rows[3]['speed'])
        self.assertAlmostEqual(rows[4]['speed'],3.6,places=5)
        self.assertNotIn('speed',result['cars'][0]['samples'][0])

if __name__=='__main__':unittest.main()
