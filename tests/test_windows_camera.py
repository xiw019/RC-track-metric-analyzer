"""Exercise the desktop video pipeline without opening any real camera."""
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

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
