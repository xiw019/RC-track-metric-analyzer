"""Exercise the desktop video pipeline without opening any real camera."""
from pathlib import Path
import errno
import math
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from practice_journal import read_history
from src.live.devices import CameraDevice, parse_devices
from src.live.receiver import WindowsReceiver
from src.web.api import create_api
from src.web.services.media import video_metadata
import timed_run


class CameraTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        with patch.dict('os.environ', {'RC_STUDIO_DATA': temp.name}):
            self.app = create_api(desktop=True, serve_frontend=False)
        self.client = self.enterContext(TestClient(
            self.app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)))
        self.camera = CameraDevice('Desk camera', '@device_one')
        self.devices = self.enterContext(patch('src.web.routes.live.cameras', return_value=[self.camera]))
        self.session = self.client.post('/api/activities', json={'name': 'Club', 'date': '2026-12-17'}).json()
        self.request = dict(activity_id=self.session['id'], device_id=self.camera.id)

    def start_capture(self, body):
        response = self.client.post('/api/live/start', json=body)
        self.assertEqual(response.status_code, 201, response.text)
        status = response.json()
        self.client.headers['X-RC-Capture'] = status['capture_id']
        return status

    def peer(self):
        client = TestClient(self.app, base_url='http://127.0.0.1', client=('127.0.0.1', 5001))
        self.addCleanup(client.close)
        return client

    def wait_for(self, predicate):
        end = time.monotonic() + 15
        while time.monotonic() < end:
            status = self.client.get('/api/live').json()
            if predicate(status):
                return status
            time.sleep(.06)
        self.fail(str(status))

    def test_new_camera_requires_review_before_using_projected_finish(self):
        from types import SimpleNamespace
        from src.live.session import LiveSession
        from src.live.track import Plane, TrackMap
        from test_track_recognition import texture

        frame = cv2.resize(texture(), (1280, 720))
        boundary = np.float64([[0, 0], [12, 0], [12, 7], [0, 7]])
        plane = Plane(np.diag([.01, .01, 1.]), None, boundary)
        def start(device, image):
            self.devices.return_value = [device]
            body = dict(self.request, automatic='data', scope='all', device_id=device.id)
            self.start_capture(body)
            session = self.app.state.live.session
            session._arrived(0, 0., image)
            track = TrackMap(image, plane, SimpleNamespace(outer=boundary))
            with patch('src.live.session.scan_track', return_value=track):
                session.detect_track()
                session._scan.join(5)
            return track
        with patch.object(LiveSession, '_receive'):
            first = start(self.camera, frame)
            self.client.put('/api/live/marks?begin=true&track_id='+first.id, json=dict(
                area=first.area, finish=[[300, 200], [400, 200]])).raise_for_status()
            self.client.post('/api/live/stop', json=dict(save=True)).raise_for_status()
            shifted = cv2.warpAffine(frame, np.float32([[1, 0, 40], [0, 1, 20]]), (1280, 720))
            other_camera = CameraDevice('New', '@two')
            second = start(other_camera, shifted)
            base = '/api/live/matches/'
            self.assertEqual(self.client.get(base+first.id).status_code, 409)
            match = self.client.get(base+second.id).json()
            self.assertEqual(match['status'], 'review', match)
            self.assertFalse(self.client.get('/api/live').json()['tracking'])
            body = dict(token=match['token'], action='confirm')
            bad = dict(body, token='f'*64)
            self.assertEqual(self.client.post(base+second.id, json=bad).status_code, 409)
            response = self.client.post(base+second.id, json=body)
            self.assertTrue(response.json()['tracking'], response.text)
            np.testing.assert_allclose(response.json()['finish'], [[340, 220], [440, 220]], atol=3)
            self.assertEqual(self.client.post(base+second.id, json=body).status_code, 409)
            self.client.post('/api/live/stop', json=dict(save=True)).raise_for_status()

            # A reviewed projection should be as reusable as a hand drawn line.
            start(other_camera, shifted)
            reused = self.client.get('/api/live').json()
            self.assertTrue(reused['tracking'])
            self.assertEqual(reused['finish'], response.json()['finish'])
            self.client.post('/api/live/stop', json=dict(save=True)).raise_for_status()

    def test_finish_defaults_follow_the_pinned_revision_or_the_private_session(self):
        from src.live.session import LiveSession
        from test_live_track import metric, scene

        def create(url, **fields):
            result = self.client.post(url, json=fields)
            result.raise_for_status()
            return result.json()

        base = '/api/track-library'
        track = create(base, name='Club')
        layouts = base + '/' + track['id'] + '/layouts'
        layout = create(layouts, name='Practice')['layouts'][0]
        revisions = layouts + '/' + layout['id'] + '/revisions'
        def publish():
            result = create(revisions, outer=[[0, 0], [6, 0], [6, 3], [0, 3]])
            return result['layouts'][0]['revisions'][-1]['id']

        def visit(pin=None):
            return create('/api/activities', name='Club', date='2026-12-18', track_revision_id=pin)['id']

        def detect(activity, *, reuse=True, expected=None, set_line=None, image=None):
            image = scene() if image is None else image
            live = self.start_capture(dict(activity_id=activity, device_id=self.camera.id,
                                           automatic='data', scope='selected'))
            self.assertFalse(live['tracking'])
            session = self.app.state.live.session
            session._arrived(0, 0., image)
            track = metric(image)
            with patch('src.live.session.scan_track', return_value=track):
                create('/api/live/track' if reuse else '/api/live/track?reuse_finish=false')
                session._scan.join(3)
            status = self.client.get('/api/live').json()
            self.assertEqual(status['track']['state'], 'ready')
            self.assertEqual(status['tracking'], bool(expected))
            self.assertEqual(status['finish'], expected or [])
            if expected:
                self.assertTrue(status['selected_only'])
            if set_line:
                self.client.put('/api/live/marks?begin=true&track_id=' + track.id,
                                json=dict(area=track.area, finish=set_line)).raise_for_status()
            create('/api/live/stop', save=True)

        first, second = publish(), publish()
        self.assertNotEqual(first, second)
        a, b, c = visit(first), visit(first), visit(second)
        original, revised = [[100, 100], [200, 100]], [[300, 100], [400, 100]]
        with patch.object(LiveSession, '_receive'):
            detect(a, set_line=original)
            detect(b, expected=original)
            detect(c, set_line=revised)
            detect(a, image=np.roll(scene(), 35, axis=1))
            detect(b, reuse=False)
            detect(a, expected=original)
            detect(b, reuse=False, set_line=revised)
            detect(a, expected=revised)
            detect(self.session['id'], set_line=original)
            detect(visit(), set_line=revised)
            detect(self.session['id'], expected=original)

    def test_shell_document_is_never_reused_across_app_upgrades(self):
        dist = self.root / 'dist'
        (dist / 'assets').mkdir(parents=True)
        (dist / 'index.html').write_text('Studio')
        with patch.dict('os.environ', {'RC_STUDIO_DATA': str(self.root)}):
            app = create_api(desktop=True, frontend_dir=dist)
        with TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)) as client:
            for url in ('/', '/?build=0.4.14.0'):
                document = client.get(url)
                self.assertEqual(document.text, 'Studio')
                self.assertEqual(document.headers['cache-control'], 'no-store')

    def test_video_devices_with_identical_labels_have_distinct_ids(self):
        output = """
[dshow @ 1] "USB 相机" (video)
[dshow @ 1]   Alternative name "@device_one"
[dshow @ 1] "USB 相机" (audio)
[dshow @ 1]   Alternative name "@microphone"
[in#0 @ 1] "USB 相机" (video)
[in#0 @ 1]   Alternative name "@device_two"
"""
        first, second = parse_devices(output)
        self.assertEqual(first.name, second.name)
        self.assertNotEqual(first.id, second.id)
        self.assertEqual(WindowsReceiver.source(second, True)[-1], 'video=@device_two')
        self.assertNotIn('-video_size', WindowsReceiver.source(first, False))

    def test_no_capture_on_list_or_invalid_device(self):
        listing = self.client.get('/api/live/devices').json()
        self.assertEqual(listing['devices'], [dict(name=self.camera.name, id=self.camera.id)])
        body = dict(self.request, device_id='video=anything')
        self.assertEqual(self.client.post('/api/live/start', json=body).status_code, 422)
        self.devices.return_value = []
        self.assertEqual(self.client.post('/api/live/start', json=self.request).status_code, 404)
        self.assertEqual(self.client.get('/api/live').json(), {'state': 'off'})

    def test_preview_delivers_new_frames_without_recording_and_closes_cleanly(self):
        source = ['-re', '-f', 'lavfi', '-i', 'testsrc2=size=640x480:rate=30']
        for reserved, automatic in enumerate((None, 'data', 'activity', 'continuous')):
            with self.subTest(automatic=automatic), patch.object(WindowsReceiver, 'source', return_value=source):
                body = dict(self.request, preview=automatic is None, automatic=automatic,
                            scope='all' if automatic else None)
                self.start_capture(body)
                live = self.wait_for(lambda s: s['state'] == 'live')
                first = self.client.get('/api/live/frame')
                self.assertEqual(first.status_code, 200)
                self.assertEqual(first.headers['X-RC-Capture'], live['capture_id'])
                second = self.client.get('/api/live/frame', params={
                    'connection': first.headers['X-Connection'], 'after': first.headers['X-Frame']})
                self.assertEqual(second.status_code, 200)
                self.assertGreater(int(second.headers['X-Frame']), int(first.headers['X-Frame']))
                self.assertNotEqual(first.content, second.content)
                capture = self.app.state.live.session
                self.assertIsNone(capture._receiver.target)
                self.assertFalse(capture.status()['tracking'])
                self.assertFalse(list((self.root / 'users/local/live').iterdir()))
                reply = self.client.post('/api/live/stop', json={})
                # Each automatic capture reserves one Run. None of them recorded video.
                runs = reply.json()['session']['runs']
                self.assertEqual(len(runs), reserved)
                self.assertFalse(any(run['sources'] for run in runs))
                self.assertFalse(any(t.is_alive() for t in capture._threads))
                self.assertFalse(list((self.root / 'users/local').rglob('*.mp4')))
                if automatic is None:
                    self.assertEqual(first.headers['X-Preview-Id'], live['preview_id'])
                else:
                    self.assertNotIn('X-Preview-Id', first.headers)

    def test_reconnected_preview_rejects_old_record_and_edit_commands(self):
        from threading import Event
        from types import SimpleNamespace

        targets = []
        frames = [Event() for _ in range(3)]
        disconnect = [Event() for _ in frames]
        retrying, reconnect = Event(), Event()

        def receiver(device, target, on_frame, *, preferred):
            i = len(targets)
            targets.append(target)

            def run():
                on_frame(0, 0., np.zeros((720, 1280, 3), np.uint8))
                frames[i].set()
                disconnect[i].wait(10)

            # Hold the second preview open until the handoff rejection has been checked.
            return SimpleNamespace(run=run, stop=(lambda: None) if i == 1 else disconnect[i].set)

        def retry(timeout):
            retrying.set()
            return not reconnect.wait(10)  # The retry timer elapsed without cancellation.

        def reject_edits(token):
            with patch('src.live.session.scan_track', return_value=None) as scan:
                edit = self.client.put('/api/live/marks', params=token, json={'finish': [[5, 1], [65, 2]]})
                self.assertEqual(edit.status_code, 409)
                self.assertEqual(self.client.post('/api/live/track', params=token).status_code, 409)
                self.assertIsNone(session._scan)
                scan.assert_not_called()

        self.enterContext(patch('src.live.session.WindowsReceiver', side_effect=receiver))
        self.addCleanup(self.app.state.live.close)
        self.start_capture(dict(self.request, preview=True))
        session = self.app.state.live.session
        self.assertTrue(frames[0].wait(5))
        old = dict(preview_id=self.client.get('/api/live').json()['preview_id'])
        marks = dict(area=[[1, 1], [100, 1], [100, 100]], finish=[[50, 5], [50, 40]])
        initial = self.client.put('/api/live/marks', json=marks).json()
        self.assertEqual((initial['area'], initial['finish']), (marks['area'], marks['finish']))
        with patch.object(session._cancel, 'wait', side_effect=retry):
            try:
                disconnect[0].set()
                self.assertTrue(retrying.wait(5))
                waiting = self.client.get('/api/live').json()
            finally:
                reconnect.set()
        self.assertTrue(frames[1].wait(5))
        live = self.client.get('/api/live').json()
        fresh = dict(preview_id=live['preview_id'])
        self.assertEqual(live['capture_id'], fresh['preview_id'])
        self.assertEqual(self.client.post('/api/live/stop', json={'save': False}).status_code, 409)
        self.client.headers['X-RC-Capture'] = live['capture_id']
        self.assertEqual(self.client.post('/api/live/record', json=old).status_code, 409)
        self.assertEqual(targets, [None, None])
        self.assertFalse(disconnect[1].is_set())
        self.assertIs(waiting.get('retrying_camera'), True)
        self.assertNotIn('retrying_camera', live)
        self.assertNotEqual(old, fresh)
        self.assertEqual(self.client.get('/api/live/frame').headers['X-Preview-Id'], fresh['preview_id'])
        reject_edits(old)
        self.assertEqual((live['area'], live['finish']), ([], []))
        self.assertEqual(self.client.get('/api/live').json()['finish'], [])

        self.client.put('/api/live/marks', params=fresh, json=marks).raise_for_status()
        try:
            self.client.post('/api/live/record', json=fresh).raise_for_status()
            self.assertFalse(frames[2].is_set())
            self.assertEqual(self.client.post('/api/live/stop', json={'save': False}).status_code, 409)
            self.assertIs(self.app.state.live.session, session)
        finally:
            disconnect[1].set()
        self.assertTrue(frames[2].wait(5))
        self.assertIsNotNone(targets[2])
        recording = self.client.get('/api/live').json()
        self.assertNotEqual(recording['capture_id'], live['capture_id'])
        self.client.headers['X-RC-Capture'] = recording['capture_id']
        reject_edits(fresh)
        self.assertEqual((recording['area'], recording['finish']), (marks['area'], marks['finish']))
        self.assertNotIn('preview_id', recording)
        frame = self.client.get('/api/live/frame')
        self.assertEqual(frame.status_code, 200)
        self.assertEqual(frame.headers['X-RC-Capture'], recording['capture_id'])
        self.assertNotIn('X-Preview-Id', frame.headers)
        disconnect[2].set()
        session._threads[0].join(5)
        self.assertFalse(session._threads[0].is_alive())
        stopped = self.client.get('/api/live').json()
        self.assertTrue(stopped['error'])
        self.assertNotIn('retrying_camera', stopped)

    def test_record_requires_current_preview_and_excludes_preview_time(self):
        source = ['-re', '-f', 'lavfi', '-i', 'testsrc2=size=640x480:rate=30']
        for body in [dict(activity_id=self.session['id'], preview=True),
                     dict(self.request, preview=True, automatic='data', scope='all'),
                     dict(self.request, automatic='data'), dict(self.request, scope='all')]:
            self.assertEqual(self.client.post('/api/live/start', json=body).status_code, 422)
        with patch.object(WindowsReceiver, 'source', return_value=source):
            self.start_capture(dict(self.request, preview=True))
            preview = self.wait_for(lambda s: s['seconds'] > 2.1)
            self.assertFalse(preview['can_save'])
            self.assertFalse(list((self.root / 'users/local/live').iterdir()))
            self.assertEqual(self.client.post('/api/live/record', json={'preview_id': 'a'*24}).status_code, 409)
            marks = dict(finish=[[50, 5], [50, 100]])
            self.client.put('/api/live/marks', json=marks).raise_for_status()
            request = dict(preview_id=preview['preview_id'])
            other = self.peer()
            self.assertEqual(other.post('/api/live/record', json=request).status_code, 409)
            other.headers['X-RC-Capture'] = preview['capture_id']
            other.post('/api/live/record', json=request).raise_for_status()
            self.assertEqual(self.client.post('/api/live/record', json=request).status_code, 409)
            live = self.wait_for(lambda s: s['can_save'])
            self.assertNotIn('preview_id', live)
            self.assertNotEqual(live['capture_id'], preview['capture_id'])
            self.assertEqual(live['finish'], marks['finish'])
            # An old Close from the preview must never discard the recording.
            self.assertEqual(self.client.post('/api/live/stop', json={'save': False}).status_code, 409)
            self.assertTrue(other.get('/api/live').json()['can_save'])
            other.headers['X-RC-Capture'] = live['capture_id']
            reply = other.post('/api/live/stop', json={'save': True})
            self.assertEqual(len(reply.json()['session']['runs']), 1)
            path, = (self.root / 'users/local/videos').glob('*.mp4')
            self.assertAlmostEqual(video_metadata(path)['duration'], live['seconds'], delta=.65)

    def test_stale_or_missing_capture_cannot_edit_or_discard_a_reopened_camera(self):
        source = ['-re', '-f', 'lavfi', '-i', 'testsrc2=size=640x480:rate=30']
        with patch.object(WindowsReceiver, 'source', return_value=source):
            old = self.start_capture(self.request)
            other = self.peer()
            other.post('/api/live/stop', json={'save': False},
                       headers={'X-RC-Capture': old['capture_id']}).raise_for_status()
            new = other.post('/api/live/start', json=self.request).json()
            self.assertNotEqual(old['capture_id'], new['capture_id'])
            current = self.wait_for(lambda s: s['can_save'])
            self.assertEqual(current['capture_id'], new['capture_id'])
            marks = dict(finish=[[10, 10], [80, 10]])
            commands = [
                ('PUT', 'marks', marks),
                ('POST', 'record', dict(preview_id=old['capture_id'])),
                ('POST', 'track', None),
                ('POST', 'arm', None),
                ('POST', 'choose/old', None),
                ('POST', 'matches/old', dict(action='decline', token='a' * 64)),
                ('GET', 'find?connection=1&frame=0', None),
                ('POST', 'cars', dict(connection=1, frame=0, cars=[dict(id=1, name='Blue', bbox=[1, 1, 9, 9])])),
                ('POST', 'stop', dict(save=False)),
            ]
            for client in (self.client, other):  # Stale window, then no precondition.
                for method, action, body in commands:
                    with self.subTest(action=action, pinned=client is self.client):
                        reply = client.request(method, '/api/live/' + action, json=body)
                        self.assertEqual(reply.status_code, 409, reply.text)
                        self.assertIn('The camera changed', reply.json()['detail'])
            still_live = other.get('/api/live').json()
            self.assertEqual(still_live['finish'], current['finish'])
            self.assertTrue(still_live['can_save'])
            other.headers['X-RC-Capture'] = new['capture_id']
            other.put('/api/live/marks', json=marks).raise_for_status()
            saved = other.post('/api/live/stop', json={'save': True}).json()
            self.assertEqual(len(saved['sources']), 1)
            reopened = self.client.get('/api/activities/' + self.session['id']).json()
            self.assertEqual(reopened['runs'], saved['session']['runs'])
            self.assertEqual(len(reopened['runs']), 1)
            path, = (self.root / 'users/local/videos').glob('*.mp4')
            self.assertGreaterEqual(video_metadata(path)['duration'], 2)

    def test_save_local_camera_to_run_without_network_or_sound(self):
        source = ['-re', '-f', 'lavfi', '-i', 'testsrc2=size=640x480:rate=30']
        with patch.object(WindowsReceiver, 'source', return_value=source), \
                patch('src.live.session.free_port') as port, patch('src.live.session.lan_addresses') as lan:
            start = self.start_capture(self.request)
            self.assertFalse(start['can_save'])
            live = self.wait_for(lambda s: s['can_save'])
            self.assertEqual(live['device'], self.camera.name)
            self.assertFalse(live['key'])
            self.assertEqual(self.client.get('/api/live/frame').status_code, 200)
            self.assertEqual(self.client.post('/api/live/start', json=self.request).status_code, 409)
            self.client.put('/api/live/marks', json={'finish': [[0, 1], [100, 1]]}).raise_for_status()
            self.assertFalse((self.root / 'users/local/live.json').exists())
            saved = self.client.post('/api/live/stop', json={'save': True})
            self.assertEqual(saved.status_code, 200, saved.text)
            self.assertEqual(saved.json()['session']['runs'][0]['name'], 'Run 1')
            self.assertEqual(len(saved.json()['sources']), 1)
            path, = (self.root / 'users/local/videos').glob('*.mp4')
            self.assertAlmostEqual(video_metadata(path)['duration'], live['seconds'], delta=.65)
            self.assertEqual(self.client.get('/api/live').json(), {'state': 'off'})
            port.assert_not_called()
            lan.assert_not_called()

    def test_unsupported_mode_falls_back_and_unplug_does_not_reconnect(self):
        modes = [['-f', 'lavfi', '-i', 'invalidtest'], ['-f', 'lavfi', '-i', 'color=s=320x240:r=15:d=3']]
        with patch.object(WindowsReceiver, 'source', side_effect=modes) as source:
            self.start_capture(self.request)
            status = self.wait_for(lambda s: s['error'])
            self.assertEqual(status['recordings'], 1)
            self.assertTrue(status['can_save'])
            self.assertEqual(source.call_count, 2)
            reply = self.client.post('/api/live/stop', json={'save': False})
            self.assertEqual(reply.json()['sources'], [])
            self.assertEqual(list((self.root / 'users/local/live').iterdir()), [])

    def test_failed_camera_returns_to_idle_without_an_empty_run(self):
        with patch.object(WindowsReceiver, 'source', return_value=['-f', 'lavfi', '-i', 'invalidtest']):
            self.start_capture(self.request)
            state = self.wait_for(lambda s: s['error'])
            self.assertFalse(state['can_save'])
            self.assertEqual(self.client.post('/api/live/stop', json={}).json()['session']['runs'], [])

    def test_automatic_practice_saves_before_stop_and_reopens(self):
        source = self.root / 'test.avi'
        video = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 20, (320, 180))
        for i in range(40):
            image = np.full((180, 320, 3), 40, np.uint8)
            angle = math.pi * i / 20
            cv2.circle(image, (160 + round(100 * math.sin(angle)), 90 - round(48 * math.cos(angle))),
                       4, (180, 230, 240), -1)
            video.write(image)
        video.release()
        path = '/api/practice/' + self.session['id'] + '/identities'
        self.assertEqual(self.client.get(path).raise_for_status().json()['entries'], [])
        with patch.object(WindowsReceiver, 'source', return_value=['-stream_loop', '-1', '-i', str(source)]):
            body = dict(self.request, automatic='activity', scope='all')
            self.start_capture(body)
            self.wait_for(lambda s: s['state'] == 'live')
            self.assertEqual(self.client.post('/api/live/arm').status_code, 409)
            self.assertEqual(self.client.post('/api/live/stop', json={'save': False}).status_code, 409)
            marks = dict(area=[[1, 1], [1279, 1], [1279, 719], [1, 719]], finish=[[640, 5], [640, 250]])
            self.client.put('/api/live/marks', json=marks).raise_for_status()
            # Only a manual recording keeps a marks file. A Run keeps its confirmed finish in the library.
            self.assertFalse(list((self.root / 'users/local').glob('live*.json')))
            self.client.post('/api/live/arm').raise_for_status()
            self.assertEqual(self.client.put('/api/live/marks', json=marks).status_code, 409)
            self.assertEqual(self.client.post('/api/activities/' + self.session['id'] + '/trash',
                                              json={'version': 1}).status_code, 409)
            state = self.wait_for(lambda s: s['cars'] and s['cars'][0]['count'] >= 2)
            self.assertAlmostEqual(state['cars'][0]['best'], 2, delta=.05)
            record, = self.client.get(path).raise_for_status().json()['entries']
            self.assertIsNone(record['reason'])
            self.assertGreaterEqual(len(record['laps']), 2)
            capture = self.app.state.live.session
            self.assertLessEqual(len(capture._times), 120)
            self.assertLessEqual(len(capture._frames), 1)
            reply = self.client.post('/api/live/stop', json={})
            reply.raise_for_status()
            run, = reply.json()['session']['runs']
            self.assertEqual(run['id'], record['run'])
            self.assertTrue(run['sources'][0]['available'])
            self.assertFalse(any(t.is_alive() for t in capture._threads))
        saved, = self.client.get(path).raise_for_status().json()['entries']
        self.assertEqual(saved['reason'], 'stopped')
        change = dict(stint=saved['id'], previous=saved['vehicle'], target=None,
                      revision=saved['revision'])
        edit = dict(changes=[change])
        updated, = self.client.patch(path, json=edit).raise_for_status().json()['entries']
        self.assertNotEqual(updated['vehicle'], saved['vehicle'])
        self.assertEqual(updated['laps'], saved['laps'])
        self.assertEqual(self.client.patch(path, json=edit).status_code, 409)
        self.assertEqual(self.client.get(path).raise_for_status().json()['entries'][0]['vehicle'], updated['vehicle'])

    def simulated_practice(self, windows, policy='data'):
        from threading import Event

        send = Event()
        stopped = Event()
        source = 'WindowsReceiver' if windows else 'Receiver'
        receiver = self.enterContext(patch('src.live.session.' + source))
        self.enterContext(patch('src.live.session.free_port', return_value=1935))
        self.enterContext(patch('src.live.session.lan_addresses', return_value=[]))

        def receive():
            if not send.wait(5) or stopped.is_set():
                return
            callback = receiver.call_args.args[-1]
            for index in range(2):
                callback(index, float(index), np.zeros((32, 32, 3), np.uint8))

        def stop():
            stopped.set()
            send.set()

        receiver.return_value.run.side_effect = receive
        receiver.return_value.stop.side_effect = stop
        body = dict(activity_id=self.session['id'], automatic=policy, scope='all')
        if windows:
            body['device_id'] = self.camera.id
        self.start_capture(body)
        return self.app.state.live.session, send, receiver

    def assert_timing_stopped(self, response, failure=None):
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()['detail'], 'Timing stopped. Check storage and restart automatic timing.')
        self.assertEqual(response.headers.get('X-Timing-Failed'), '1')
        self.assertEqual(response.headers.get('X-Timing-Failure'), failure)
        self.assertEqual(self.client.get('/api/live').json(), {'state': 'off'})

    def test_writer_failure_is_terminal_for_camera_and_phone(self):
        for windows in (True, False):
            with self.subTest(windows=windows):
                session, send, receiver = self.simulated_practice(windows)
                store = session.practice.store
                _, key, _ = timed_run.admit(store, None, 0)
                store.start_stream()

                def duplicate_lap(at, *args, **kwargs):
                    store.sample(key, at, (10, 10, 20, 20))
                    store.flush(lap=(key, 1, at, 1.0))

                # Inspect the failure while the last good frame is still buffered.
                statuses = []
                disconnect = session.practice.disconnect

                def closing(reason):
                    statuses.append(session.status())
                    disconnect(reason)

                with patch.object(session.practice, 'frame', duplicate_lap), \
                        patch.object(session.practice, 'disconnect', closing), self.assertLogs('src.live'):
                    send.set()
                    session._threads[0].join(5)
                    statuses.append(self.client.get('/api/live').json())
                    reply = self.client.post('/api/live/stop', json={'save': True})
                self.assertFalse(session._threads[0].is_alive())
                receiver.assert_called_once()
                self.assertEqual(len(statuses), 2)
                for status in statuses:
                    self.assertEqual(status['state'], 'waiting')
                    self.assertFalse(status['tracking'])
                    self.assertEqual(status['error'], 'Timing stopped. Check storage and restart automatic timing.')
                    self.assertIs(status.get('timing_failed'), True)
                    self.assertNotIn('timing_failure', status)
                self.assert_timing_stopped(reply)
                saved = next(r for r in read_history(store) if r['id'] == key)
                self.assertEqual(saved['reason'], 'interrupted')
                self.assertEqual([lap['at'] for lap in saved['laps']], [0])
                self.assertEqual(saved['seen'], 0)
                self.simulated_practice(windows)
                self.assertNotIn('timing_failed', self.client.get('/api/live').json())
                self.client.post('/api/live/stop', json={'save': True}).raise_for_status()

    def test_sqlite_full_survives_cleanup_and_keeps_the_last_committed_lap(self):
        from src.web.services.activity_catalogue import CatalogueUnavailable
        from src.web.services.practice_writer import Measurements

        session, send, _ = self.simulated_practice(True)
        store = session.practice.store
        _, key, _ = timed_run.admit(store, None, 0)
        store.start_stream()
        apply = Measurements.apply
        disconnect = session.practice.disconnect
        codes = []

        def bounded(batch, db):
            if batch.photos:
                # SQLite will not shrink an existing file. Cap it at its current size.
                db.execute('PRAGMA max_page_count=1')
            try:
                return apply(batch, db)
            except sqlite3.Error as exc:
                codes.append(exc.sqlite_errorcode)
                raise

        def write(at, *args, **kwargs):
            store.sample(key, at, (10, 10, 20, 20))
            if at:
                store.capture_photo(key, bytes(128 * 1024))
            store.flush(lap=(key, int(at) + 1, at, 1.0))

        def cleanup(reason):
            try:
                disconnect(reason)
            except CatalogueUnavailable:
                raise CatalogueUnavailable('Secondary cleanup error') from None

        with patch.object(Measurements, 'apply', bounded), patch.object(session.practice, 'frame', write), \
                patch.object(session.practice, 'disconnect', cleanup), self.assertLogs('src.live'):
            send.set()
            session._threads[0].join(5)
            status = self.client.get('/api/live').json()
            reply = self.client.post('/api/live/stop', json={'save': True})
        self.assertEqual(codes, [sqlite3.SQLITE_FULL])
        [saved] = read_history(store)
        self.assertEqual((saved['reason'], saved['seen'], len(saved['laps'])), ('interrupted', 0, 1))
        self.assertIs(status['timing_failed'], True)
        self.assertEqual(status.get('timing_failure'), 'storage_full')
        self.assert_timing_stopped(reply, 'storage_full')

    def test_stop_classifies_only_confirmed_exhaustion(self):
        from src.web.services.activity_catalogue import CatalogueUnavailable

        for cause, expected in [(OSError(errno.ENOSPC, 'write failed'), 'storage_full'),
                                (sqlite3.OperationalError('database is locked'), None),
                                (OSError(errno.EIO, 'disk is full'), None)]:
            with self.subTest(cause=cause):
                session, _, _ = self.simulated_practice(False)

                def fail(reason):
                    raise CatalogueUnavailable('Could not close the Run') from cause

                with patch.object(session.practice.store, 'end_run', fail), self.assertLogs('src.live'):
                    self.assert_timing_stopped(self.client.post('/api/live/stop', json={'save': True}), expected)

    def test_end_run_failure_releases_camera_but_unrelated_503_is_not_terminal(self):
        from src.web.services.activity_catalogue import CatalogueUnavailable

        with patch('src.web.routes.live.cameras', side_effect=OSError('unavailable')):
            failed = self.client.get('/api/live/devices')
        self.assertEqual(failed.status_code, 503)
        self.assertNotIn('X-Timing-Failed', failed.headers)
        self.assertNotIn('X-Timing-Failure', failed.headers)
        session, _, _ = self.simulated_practice(True)
        with patch.object(session.practice.store, 'end_run', side_effect=CatalogueUnavailable('full')), \
                self.assertLogs('src.live'):
            self.assert_timing_stopped(self.client.post('/api/live/stop', json={'save': True}))

    def test_video_only_failure_keeps_timing_enabled(self):
        session, _, _ = self.simulated_practice(True, 'activity')
        practice = session.practice
        practice.arm([(0, 0), (1200, 0), (800, 700)], [(50, 0), (50, 100)])
        with patch.object(practice.clips, 'frame', side_effect=OSError(errno.ENOSPC, 'full')), \
                self.assertLogs('src.live'):
            practice.frame(0, np.zeros((720, 1280, 3), np.uint8), b'')
        status = self.client.get('/api/live').json()
        self.assertNotIn('timing_failed', status)
        self.assertNotIn('timing_failure', status)
        self.assertTrue(status['tracking'])
        self.assertEqual(status['storage'], 'data')
        self.assertIn('Timing continues', status['error'])
        self.client.post('/api/live/stop', json={'save': True}).raise_for_status()

    def test_automatic_reconnect_does_not_invent_another_run(self):
        source = ['-f', 'lavfi', '-i', 'color=s=320x240:r=20:d=1']
        with patch.object(WindowsReceiver, 'source', return_value=source) as camera:
            self.start_capture(dict(self.request, automatic='data', scope='all'))
            status = self.wait_for(lambda s: s['error'] and camera.call_count >= 2)
            self.assertNotIn('timing_failed', status)
            reply = self.client.post('/api/live/stop', json={})
            run, = reply.json()['session']['runs']
            self.assertEqual((run['id'], run['sources']), (status['run_id'], []))
            self.assertFalse(list((self.root / 'users/local/live').iterdir()))
            self.assertEqual(self.client.get('/api/live').json(), {'state': 'off'})
