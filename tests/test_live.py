"""A synthetic phone streams a car around a small oval to the live camera."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
import unittest.mock

import cv2
from fastapi.testclient import TestClient
import numpy as np

from src.core.lap_detector import LapDetector
from src.live.receiver import finish_recording, frame_rate
from src.live.timing import LapClock, LiveTracker
from src.web.api import create_api
from src.web.preview import encoder
from src.web.services import media

LAP, FPS = 2.5, 30


def position(t):
    angle = 2 * math.pi * t / LAP - 1
    return 640 + 400 * math.cos(angle), 360 + 220 * math.sin(angle)


def make_video(path: Path, seconds: float):
    """White car on a dark track with a little texture. It crosses x=640 at the top."""
    floor = np.full((720, 1280, 3), 45, np.uint8)
    floor[::40] = 60
    args = [encoder(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1280x720',
            '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'ultrafast', '-g', '15',
            '-pix_fmt', 'yuv420p', str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
        for k in range(round(seconds * FPS)):
            image = floor.copy()
            x, y = position(k / FPS)
            cv2.ellipse(image, (round(x), round(y)), (17, 11), 0, 0, 360, (235, 235, 235), -1)
            process.stdin.write(image.tobytes())
        process.stdin.close()


def wait(condition, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if value := condition():
            return value
        time.sleep(.05)
    raise AssertionError('Timed out.')


class ReceiverWatchdogTests(unittest.TestCase):
    def test_watchdog_ignores_long_callback_then_detects_a_real_stall(self):
        from unittest.mock import patch
        from src.live.receiver import HEIGHT, WIDTH, STALL_SECONDS, Receiver

        def tick(at):
            clock.monotonic.return_value = at
            with patch.object(receiver._closed, 'wait', side_effect=[False, True]):
                receiver._watch()

        def on_frame(index, at, image):
            tick(STALL_SECONDS + 1)
            process.kill.assert_not_called()

        def read(size):
            if not receiver.connected:
                return bytes(WIDTH * HEIGHT * 3)
            tick(STALL_SECONDS + 2)
            process.kill.assert_not_called()
            tick(2 * STALL_SECONDS + 2)
            process.kill.assert_called_once()
            return b''

        with patch('src.live.receiver.time') as clock, patch('src.live.receiver.encoder'), \
                patch('src.live.receiver.subprocess.Popen') as open_process:
            clock.monotonic.return_value = 0
            process = open_process.return_value
            process.poll.return_value = process.stdin = None
            process.stdout.read.side_effect = read
            with patch('src.live.receiver.threading.Thread'):
                receiver = Receiver(0, 'test', None, on_frame)
            receiver.times.append(0)
            receiver.run()


class LiveCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.media = tempfile.TemporaryDirectory()
        cls.video = Path(cls.media.name) / 'phone.mp4'
        make_video(cls.video, 14)

    @classmethod
    def tearDownClass(cls):
        cls.media.cleanup()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        with unittest.mock.patch.dict('os.environ', {'RC_STUDIO_DATA': folder.name}):
            app = create_api(desktop=True, serve_frontend=False)
        app.state.live.host = '127.0.0.1'  # Tests never open a public port.
        self.client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.activity = self.client.post('/api/activities', json={'name': 'Club', 'date': '2026-12-16'}).json()

    def start(self):
        reply = self.client.post('/api/live/start', json={'activity_id': self.activity['id']})
        self.assertEqual(reply.status_code, 201, reply.text)
        status = reply.json()
        self.client.headers['X-RC-Capture'] = status['capture_id']
        return status

    def stream(self, info, key=None):
        url = f"rtmp://127.0.0.1:{info['port']}/live/{key or info['key']}"
        process = subprocess.Popen([encoder(), '-loglevel', 'error', '-re', '-i', str(self.video), '-c', 'copy',
                                    '-f', 'flv', url], stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def status(self):
        return self.client.get('/api/live').json()

    def test_a_streamed_run_is_timed_live_and_saved_to_the_session(self):
        self.assertEqual(self.status(), {'state': 'off'})
        info = self.start()
        time.sleep(1)
        phone = self.stream(info)
        wait(lambda: self.status()['state'] == 'live' and self.status()['seconds'] > 3)
        marks = {'area': [[100, 50], [1180, 50], [1180, 670], [100, 670]], 'finish': [[640, 60], [640, 260]]}
        self.assertEqual(self.client.put('/api/live/marks', json=marks).status_code, 200)
        picture = self.client.get('/api/live/frame')
        frame, connection = int(picture.headers['x-frame']), int(picture.headers['x-connection'])
        self.assertEqual(cv2.imdecode(np.frombuffer(picture.content, np.uint8), 1).shape, (720, 1280, 3))
        x, y = position(frame / FPS)
        boxes = self.client.get('/api/live/find', params={'connection': connection, 'frame': frame}).json()
        self.assertEqual(len(boxes), 1)
        self.assertLess(math.dist((x, y), (boxes[0][0] + boxes[0][2] / 2, boxes[0][1] + boxes[0][3] / 2)), 4)
        body = {'connection': connection, 'frame': frame,
                'cars': [{'id': 1, 'name': 'White', 'bbox': boxes[0]}]}
        reply = self.client.post('/api/live/cars', json=body)
        self.assertEqual(reply.status_code, 200, reply.text)
        car = wait(lambda: len(self.status()['cars'][0]['laps']) >= 2 and self.status())['cars'][0]
        for lap in car['laps']:
            self.assertAlmostEqual(lap['time'], LAP, delta=.03)
        self.assertAlmostEqual(car['best'], LAP, delta=.03)
        phone.wait(20)
        wait(lambda: self.status()['recordings'] == 1)
        done = self.client.post('/api/live/stop', json={}).json()
        self.assertEqual(len(done['session']['runs']), 1)
        self.assertEqual(done['session']['runs'][0]['sources'][0]['id'], done['sources'][0])
        saved = next((self.root / 'users/local/videos').iterdir())
        meta = media.video_metadata(saved)
        self.assertAlmostEqual(meta['duration'], 14, delta=.3)
        self.assertAlmostEqual(meta['fps'], FPS, delta=.05)
        self.assertEqual(list((self.root / 'users/local/live').iterdir()), [])
        self.assertEqual(self.status(), {'state': 'off'})
        # The tripod marks are offered again for the next outing.
        self.assertEqual(self.start()['finish'], marks['finish'])

    def test_a_wrong_key_is_refused_and_leaves_no_picture(self):
        info = self.start()
        time.sleep(1)
        self.stream(info, 'guessed')
        wait(lambda: self.status()['refused'] == 1)
        self.assertEqual(self.status()['state'], 'waiting')
        self.assertEqual(self.client.get('/api/live/frame').status_code, 204)
        # The right phone can still connect.
        time.sleep(.5)
        self.stream(info)
        wait(lambda: self.status()['state'] == 'live')
        self.assertEqual(self.client.post('/api/live/stop', json={'save': False}).json()['sources'], [])

    def test_requests_need_a_live_session_and_valid_marks(self):
        self.assertEqual(self.client.get('/api/live/frame').status_code, 404)
        self.assertEqual(self.client.post('/api/live/start', json={'activity_id': '0' * 24}).status_code, 404)
        self.start()
        again = self.client.post('/api/live/start', json={'activity_id': self.activity['id']})
        self.assertEqual(again.status_code, 409)
        for marks in ({'finish': [[1, 1]]}, {'area': [[1, 1], [2, 2]]}, {'finish': [[1, 1], [5000, 1]]}):
            self.assertEqual(self.client.put('/api/live/marks', json=marks).status_code, 422, marks)

    def test_dropped_frames_keep_the_recording_in_real_time(self):
        with tempfile.TemporaryDirectory() as folder:
            part, target = Path(folder) / 'part.mp4', Path(folder) / 'saved.mp4'
            # Lose one second of the stream, as weak Wi-Fi does.
            subprocess.run([encoder(), '-y', '-loglevel', 'error', '-i', str(self.video), '-vf',
                            "select='not(between(t,5,6))'", '-fps_mode', 'passthrough', str(part)], check=True)
            times = [k / FPS for k in range(14 * FPS) if not 5 <= k / FPS <= 6]
            self.assertAlmostEqual(frame_rate(times), FPS, delta=.1)
            finish_recording(part, target, times)
            self.assertAlmostEqual(media.video_metadata(target)['duration'], 14, delta=.2)


class LapClockTests(unittest.TestCase):
    def test_laps_found_while_arriving_match_a_full_search(self):
        rng = np.random.default_rng(3)
        rows = []
        for k in range(1800):
            x, y = position(k / FPS)
            seen = not (k % 75 in (20, 21, 22)) and rng.random() > .1
            rows.append(dict(frame=k + 40, x=x + rng.normal(0, .6), y=y + rng.normal(0, .6),
                             observed=seen, state='tracked' if seen else 'predicted'))
        line = [(640, 60), (640, 260)]
        full = LapDetector(*line).detect_session_laps(rows, FPS, world=False)
        clock, live = LapClock(line), []
        times = [k / FPS for k in range(1840)]
        for end in range(6, 1801, 6):
            live += clock.laps(rows[:end], times, FPS)
        self.assertGreater(len(full), 20)
        self.assertEqual([round(lap['time'], 6) for lap in live], [round(lap.lap_time, 6) for lap in full])

    def test_a_long_gap_gives_no_time_but_restarts_the_running_lap(self):
        line = [(640, 60), (640, 260)]
        rows = []
        for k in range(round(6.5 * LAP * FPS)):
            x, y = position(k / FPS)
            # Out of sight for 1.5 s. The car passes the line unseen.
            seen = not 2.3 * LAP * FPS < k < 2.3 * LAP * FPS + 1.5 * FPS
            rows.append(dict(frame=k, x=x, y=y, observed=seen, state='tracked' if seen else 'lost'))
        clock, laps = LapClock(line), []
        times = [k / FPS for k in range(len(rows))]
        for end in range(6, len(rows) + 1, 6):
            laps += clock.laps(rows[:end], times, FPS)
        self.assertGreaterEqual(len(laps), 3)
        for lap in laps:
            self.assertAlmostEqual(lap['time'], LAP, delta=.02)
        self.assertEqual(clock.start, laps[-1]['end'])


class RejoinTests(unittest.TestCase):
    def test_missing_cars_share_one_comparison_per_body_and_frame(self):
        from src.live.rejoin import Rejoin, _Body

        image = np.full((120, 200, 3), 45, np.uint8)
        tracker = Rejoin(image, [(20, 20, 12, 8), (35, 20, 12, 8)], image, 30)
        body = _Body(path=[(k, (20 + 5*k, 20), (20 + 5*k, 20, 12, 8)) for k in range(1, 7)],
                     looks=[(12, tracker.views[0][0])])
        tracker._follow = unittest.mock.Mock(return_value=[body])
        tracker._similarity = unittest.mock.Mock(side_effect=[.95, .94, .95, .7])
        cars = [[dict(frame=0, observed=True, x=x, y=20), dict(frame=6, observed=False)]
                for x in (20, 35)]
        self.assertEqual(tracker.update(image, 6, cars), {})
        self.assertEqual(tracker._similarity.call_count, 2)
        body.path.append((7, (55, 20), (55, 20, 12, 8)))
        for samples in cars:
            samples.append(dict(frame=7, observed=False))
        self.assertEqual(tracker.update(image, 7, cars), {0: body})
        self.assertEqual(tracker._similarity.call_count, 4)


    def follow(self, rejoin):
        """Two equal white cars pass behind a screen, one after the other."""
        fps, lap = 60, 4.
        floor = np.full((720, 1280, 3), 45, np.uint8)
        floor[::40] = 60

        def place(car, k):
            angle = 2 * math.pi * (k / fps / lap + car / 2) - 1
            return 640 + 400 * math.cos(angle), 360 + 220 * math.sin(angle)

        def frame(k):
            image = floor.copy()
            for car in (0, 1):
                x, y = place(car, k)
                cv2.ellipse(image, (round(x), round(y)), (17, 11), 0, 0, 360, (235, 235, 235), -1)
            image[480:720, 560:800] = floor[480:720, 560:800]
            return image

        boxes = [[x - 19, y - 13, 38, 26] for x, y in (place(0, 0), place(1, 0))]
        tracker = LiveTracker(0, frame(0), [frame(k) for k in range(0, 240, 17)],
                              [dict(id=i, name=str(i), bbox=box) for i, box in enumerate(boxes)], fps,
                              [(640, 60), (640, 260)])
        if not rejoin:
            tracker.rejoin = None
        times, laps = [k / fps for k in range(1000)], [[], []]
        for k in range(1, 1000):
            tracker.update(k, frame(k))
            if k % 6 == 0:
                for i, found in enumerate(tracker.new_laps(times[:k + 1])):
                    laps[i] += [lap['time'] for lap in found]
        rows = [car['samples'][-1] for car in tracker.result['cars']]
        errors = [math.dist((row['x'], row['y']), place(i, 999)) for i, row in enumerate(rows)]
        return laps, errors

    def test_equal_cars_return_to_their_own_track_after_a_screen(self):
        laps, errors = self.follow(True)
        for times, error in zip(laps, errors):
            self.assertGreaterEqual(len(times), 3)
            for value in times:
                self.assertAlmostEqual(value, 4., delta=.05)
            self.assertLess(error, 12)


if __name__ == '__main__':
    unittest.main()
