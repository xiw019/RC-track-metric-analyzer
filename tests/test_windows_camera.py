"""Exercise the desktop video pipeline without opening any real camera."""
import json
from pathlib import Path
import math
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.live.devices import CameraDevice, parse_devices
from src.live.receiver import WindowsReceiver
from src.web.api import create_api
from src.web.services.media import video_metadata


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

    def wait_for(self, predicate):
        end = time.monotonic() + 15
        while time.monotonic() < end:
            status = self.client.get('/api/live').json()
            if predicate(status):
                return status
            time.sleep(.06)
        self.fail(str(status))

    def test_guarded_capture_rejects_late_commands_and_frame_cursors(self):
        from src.live.session import LiveSession

        with patch.object(LiveSession, '_receive'):
            def start(**options):
                response = self.client.post('/api/live/start', json=dict(self.request, guarded=True, **options))
                self.assertEqual(response.status_code, 201, response.text)
                return {'X-Live-Capture': response.json()['capture_id']}

            old = start(preview=True)
            self.client.post('/api/live/stop', headers=old, json=dict(save=False)).raise_for_status()
            current = start(automatic='data', scope='all')
            self.assertNotEqual(old, current)
            for headers in (old, {}):
                for method, path, body in [
                        ('POST', 'stop', dict(save=True)), ('POST', 'track', None),
                        ('PUT', 'marks', dict(finish=[[2, 3], [5, 6]])),
                        ('POST', 'arm', None), ('GET', 'frame', None)]:
                    response = self.client.request(method, '/api/live/' + path, headers=headers, json=body)
                    self.assertEqual(response.status_code, 409, (path, response.text))
                    self.assertIn('capture', response.json()['detail'])
            status = self.client.get('/api/live').json()
            self.assertEqual(status['capture_id'], current['X-Live-Capture'])
            self.assertEqual(status['finish'], [])
            self.client.post('/api/live/stop', headers=current, json=dict(save=True)).raise_for_status()
            preview = start(preview=True)
            self.assertEqual(self.client.post('/api/live/stop', headers=old, json=dict(save=False)).status_code, 409)
            self.client.post('/api/live/stop', headers=preview, json=dict(save=False)).raise_for_status()

    def test_optional_marks_failure_reports_active_timing(self):
        from src.live.session import LiveSession
        from test_live_track import scene

        with patch.object(LiveSession, '_receive'):
            self.client.post('/api/live/start', json=dict(self.request, automatic='data', scope='all')).raise_for_status()
            session = self.app.state.live.session
            session._arrived(0, 0., scene())
            marks = dict(area=[[0, 0], [600, 0], [600, 400]], finish=[[300, 100], [400, 100]])
            with self.assertLogs('src.web.routes.live', level='WARNING'), patch(
                    'src.web.routes.live.RecordingStore.atomic_json', side_effect=OSError('disk full')):
                reply = self.client.put('/api/live/marks?begin=true', json=marks)
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertTrue(reply.json()['tracking'])
            self.assertTrue(reply.json()['setup_warning'])
            self.assertEqual(self.client.get('/api/live').json()['setup_warning'], reply.json()['setup_warning'])
            self.client.post('/api/live/stop', json=dict(save=True)).raise_for_status()

    def test_optional_marks_read_error_does_not_reserve_an_unusable_run(self):
        from src.live.session import LiveSession

        with patch.object(LiveSession, '_receive'), patch('src.web.routes.live.read_optional', side_effect=OSError):
            response = self.client.post('/api/live/start', json=dict(self.request, automatic='data', scope='all'))
            self.assertEqual(response.status_code, 201)
            self.assertTrue(response.json()['setup_warning'])
            self.assertEqual(response.json()['finish'], [])
            self.assertFalse(response.json()['tracking'])
            self.client.post('/api/live/stop', json=dict(save=True)).raise_for_status()

    def test_overhead_finish_is_validated_and_saved_in_camera_pixels(self):
        from src.live.session import LiveSession
        from test_live_track import metric, scene

        with patch.object(LiveSession, '_receive'):
            self.client.post('/api/live/start', json=dict(self.request, automatic='data', scope='all')).raise_for_status()
            session = self.app.state.live.session
            session._arrived(0, 0., scene())
            track = metric(scene())
            with patch('src.live.session.scan_track', return_value=track):
                session.detect_track()
                session._scan.join(3)
            line = [[300, 200], [400, 200]]
            points = track.project(line)
            base = '/api/live/marks?begin=true&finish_space=overhead'
            url = base + '&track_id=' + track.id
            def submit(path, finish):
                return self.client.put(path, json=dict(area=track.area, finish=finish))

            self.assertEqual(submit(base, points).status_code, 409)
            self.assertEqual(submit(base + '&track_id=old', points).status_code, 409)
            track.check.misses = 1
            self.assertEqual(submit(url, points).status_code, 409)
            track.check.misses = 0
            outside = dict(area=[[0, 0], [100, 0], [100, 100]], finish=points)
            self.assertEqual(self.client.put(url, json=outside).status_code, 409)
            self.assertEqual(session.area, track.area)
            for invalid in ([], points[:1], [points[0]] * 2, [[0, 0], points[1]],
                            [[track.width + 1, 10], points[1]]):
                self.assertEqual(submit(url, invalid).status_code, 422)
            self.assertFalse(session.status()['tracking'])
            self.assertFalse(session.status()['finish'])
            marks = self.root / 'users/local' / session.marks_name(self.camera)
            self.assertFalse(marks.exists())
            reply = submit(url, points)
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertTrue(reply.json()['tracking'])
            np.testing.assert_allclose(reply.json()['finish'], line, atol=.02)
            np.testing.assert_allclose(reply.json()['track']['finish'], points, atol=.02)
            np.testing.assert_allclose(json.loads(marks.read_bytes())['finish'], line, atol=.02)
            self.client.post('/api/live/stop', json=dict(save=True)).raise_for_status()

    def test_new_camera_requires_review_before_using_projected_finish(self):
        from types import SimpleNamespace
        from src.live.session import LiveSession
        from src.live.track import Plane, TrackMap
        from test_track_recognition import texture

        frame = cv2.resize(texture(), (1280, 720))
        boundary = np.float64([[0, 0], [12, 0], [12, 7], [0, 7]])
        plane = Plane(np.diag([.01, .01, 1.]), None, boundary)
        def start(device, image, *, reuse=True):
            self.devices.return_value = [device]
            body = dict(self.request, automatic='data', scope='all', device_id=device.id)
            self.client.post('/api/live/start', json=body).raise_for_status()
            session = self.app.state.live.session
            session._arrived(0, 0., image)
            track = TrackMap(image, plane, SimpleNamespace(outer=boundary))
            with patch('src.live.session.scan_track', return_value=track):
                session.detect_track(reuse_finish=reuse)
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

            # A redraw supersedes all earlier camera projections in this scope.
            redrawn = start(self.camera, frame, reuse=False)
            self.client.put('/api/live/marks?begin=true&track_id='+redrawn.id, json=dict(
                area=redrawn.area, finish=[[300, 350], [400, 350]])).raise_for_status()
            self.client.post('/api/live/stop', json=dict(save=True)).raise_for_status()
            again = start(other_camera, shifted)
            self.assertFalse(self.client.get('/api/live').json()['tracking'])
            updated = self.client.get(base+again.id).json()
            self.assertEqual(updated['status'], 'review')
            self.assertEqual(self.client.post(base+again.id, json=body).status_code, 409)
            result = self.client.post(base+again.id, json=dict(token=updated['token'], action='confirm'))
            self.assertTrue(result.json()['tracking'], result.text)
            np.testing.assert_allclose(result.json()['finish'], [[340, 370], [440, 370]], atol=3)
            self.client.post('/api/live/stop', json=dict(save=True)).raise_for_status()

            layout = start(CameraDevice('Third', '@three'), shifted)
            candidate = self.client.get(base+layout.id).json()
            self.assertEqual(candidate['status'], 'review')
            aligned = self.client.post(base+layout.id, json=dict(token=candidate['token'], action='align'))
            self.assertEqual(aligned.status_code, 200, aligned.text)
            self.assertTrue(aligned.json()['track']['reviewed'])
            self.assertFalse(aligned.json()['finish'])
            self.assertFalse(aligned.json()['tracking'])
            self.assertEqual(aligned.json()['phase'], 'finish')
            self.assertIsNotNone(layout.registration)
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
            live = create('/api/live/start', activity_id=activity, device_id=self.camera.id,
                          automatic='data', scope='selected')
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
        for automatic in (None, 'data', 'activity', 'continuous'):
            with self.subTest(automatic=automatic), patch.object(WindowsReceiver, 'source', return_value=source):
                body = dict(self.request, preview=automatic is None, automatic=automatic)
                self.client.post('/api/live/start', json=body).raise_for_status()
                self.wait_for(lambda s: s['state'] == 'live')
                first = self.client.get('/api/live/frame')
                self.assertEqual(first.status_code, 200)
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
                self.assertEqual(reply.json()['session']['runs'], [])
                self.assertFalse(any(t.is_alive() for t in capture._threads))
                self.assertFalse(list((self.root / 'users/local').rglob('*.mp4')))

    def test_record_requires_current_preview_and_excludes_preview_time(self):
        source = ['-re', '-f', 'lavfi', '-i', 'testsrc2=size=640x480:rate=30']
        for body in [dict(activity_id=self.session['id'], preview=True),
                     dict(self.request, preview=True, automatic='data')]:
            self.assertEqual(self.client.post('/api/live/start', json=body).status_code, 422)
        with patch.object(WindowsReceiver, 'source', return_value=source):
            self.client.post('/api/live/start', json=dict(self.request, preview=True)).raise_for_status()
            preview = self.wait_for(lambda s: s['seconds'] > 2.1)
            self.assertFalse(preview['can_save'])
            self.assertFalse(list((self.root / 'users/local/live').iterdir()))
            self.assertEqual(self.client.post('/api/live/record', json={'preview_id': 'a'*24}).status_code, 409)
            marks = dict(finish=[[50, 5], [50, 100]])
            self.client.put('/api/live/marks', json=marks).raise_for_status()
            request = dict(preview_id=preview['preview_id'])
            self.client.post('/api/live/record', json=request).raise_for_status()
            self.assertEqual(self.client.post('/api/live/record', json=request).status_code, 409)
            live = self.wait_for(lambda s: s['can_save'])
            self.assertNotIn('preview_id', live)
            self.assertEqual(live['finish'], marks['finish'])
            reply = self.client.post('/api/live/stop', json={'save': True})
            self.assertEqual(len(reply.json()['session']['runs']), 1)
            path, = (self.root / 'users/local/videos').glob('*.mp4')
            self.assertAlmostEqual(video_metadata(path)['duration'], live['seconds'], delta=.65)

    def test_save_local_camera_to_run_without_network_or_sound(self):
        source = ['-re', '-f', 'lavfi', '-i', 'testsrc2=size=640x480:rate=30']
        with patch.object(WindowsReceiver, 'source', return_value=source), \
                patch('src.live.session.free_port') as port, patch('src.live.session.lan_addresses') as lan:
            start = self.client.post('/api/live/start', json=self.request)
            self.assertEqual(start.status_code, 201, start.text)
            self.assertFalse(start.json()['can_save'])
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
            self.client.post('/api/live/start', json=self.request).raise_for_status()
            status = self.wait_for(lambda s: s['error'])
            self.assertEqual(status['recordings'], 1)
            self.assertTrue(status['can_save'])
            self.assertEqual(source.call_count, 2)
            reply = self.client.post('/api/live/stop', json={'save': False})
            self.assertEqual(reply.json()['sources'], [])
            self.assertEqual(list((self.root / 'users/local/live').iterdir()), [])

    def test_failed_camera_returns_to_idle_without_an_empty_run(self):
        with patch.object(WindowsReceiver, 'source', return_value=['-f', 'lavfi', '-i', 'invalidtest']):
            self.client.post('/api/live/start', json=self.request).raise_for_status()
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
        url = '/api/practice/' + self.session['id']
        self.assertEqual(self.client.get(url).json(), [])
        with patch.object(WindowsReceiver, 'source', return_value=['-stream_loop', '-1', '-i', str(source)]):
            body = dict(self.request, automatic='activity')
            self.client.post('/api/live/start', json=body).raise_for_status()
            self.wait_for(lambda s: s['state'] == 'live')
            self.assertEqual(self.client.post('/api/live/arm').status_code, 409)
            self.assertEqual(self.client.post('/api/live/stop', json={'save': False}).status_code, 409)
            marks = dict(area=[[1, 1], [1279, 1], [1279, 719], [1, 719]], finish=[[640, 5], [640, 250]])
            self.client.put('/api/live/marks', json=marks).raise_for_status()
            self.client.post('/api/live/arm').raise_for_status()
            self.assertEqual(self.client.put('/api/live/marks', json=marks).status_code, 409)
            self.assertEqual(self.client.post('/api/activities/' + self.session['id'] + '/trash',
                                              json={'version': 1}).status_code, 409)
            state = self.wait_for(lambda s: s['cars'] and s['cars'][0]['count'] >= 2)
            self.assertAlmostEqual(state['cars'][0]['best'], 2, delta=.05)
            record, = self.client.get(url).json()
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
        saved, = self.client.get(url).json()
        self.assertEqual(saved['reason'], 'stopped')
        path = url + '/' + saved['id']
        edit = dict(previous=saved['vehicle'], vehicle=None)
        updated, = self.client.put(path, json=edit).json()
        self.assertNotEqual(updated['vehicle'], saved['vehicle'])
        self.assertEqual(updated['laps'], saved['laps'])
        self.assertEqual(self.client.put(path, json=edit).status_code, 409)

    def test_automatic_reconnect_does_not_invent_a_run(self):
        source = ['-f', 'lavfi', '-i', 'color=s=320x240:r=20:d=1']
        with patch.object(WindowsReceiver, 'source', return_value=source) as camera:
            self.client.post('/api/live/start', json=dict(self.request, automatic='data')).raise_for_status()
            self.wait_for(lambda s: s['error'] and camera.call_count >= 2)
            reply = self.client.post('/api/live/stop', json={})
            self.assertEqual(reply.json()['session']['runs'], [])
            self.assertFalse(list((self.root / 'users/local/live').iterdir()))
            self.assertEqual(self.client.get('/api/live').json(), {'state': 'off'})
