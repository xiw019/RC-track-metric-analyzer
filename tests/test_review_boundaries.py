"""Regression cases for the boundaries between live input, identity and analysis."""
from datetime import date
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from practice_journal import read_history
from src.analysis.trajectory_csv import trajectory_csv
from src.core.lap_detector import LapDetector
from src.domain.activity import ActivitySession
from src.domain.practice import Gate
from src.live.session import LiveSession
from src.web.routes.live import StintMove
from src.web.services.activity_catalogue import Conflict
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore
from run_fixture import stub_link
from src.web.services.result_service import ResultService
from src.web.services.vehicle_library import VehicleLibrary
import timed_run


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.media = RecordingStore(self.root)
        self.workspace = ActivityWorkspace(self.media, 'local')
        self.key = 'a' * 24
        self.workspace.catalogue.save(ActivitySession(self.key, 'Test', date.today()))
        self.store = PracticeStore(self.workspace, self.key)
        self.store.prepare()

    def test_camera_and_tracking_share_a_reservation_even_during_startup(self):
        from concurrent.futures import ThreadPoolExecutor
        from fastapi.testclient import TestClient
        from browser_fixture import seed, measured_run
        from src.web.api import create_api
        root = self.root / 'admission'
        measured_run(root, *seed(root))
        with patch.dict('os.environ', {'RC_STUDIO_DATA': str(root)}):
            app = create_api(desktop=True, serve_frontend=False)
        app.state.live.host = '127.0.0.1'
        client = self.enterContext(TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)))
        session = client.get('/api/activities').json()[0]
        url = '/api/videos/' + session['runs'][0]['sources'][0]['id'] + '/track'
        versions = client.get(url.removesuffix('/track') + '/results').headers
        headers = {key: versions[key] for key in ('X-RC-Tracks', 'X-RC-Setup')}
        job = dict(frame=0, end_frame=45, bidirectional=False, device='cpu',
                   cars=[dict(id=7, name='Amber', bbox=[101, 36, 14, 14])])
        start = dict(activity_id=session['id'], automatic='data', scope='all')
        ready, release = threading.Event(), threading.Event()
        def fail_open(*args, **kwargs):
            ready.set()
            release.wait(5)
            raise OSError('camera lost')
        with patch('src.web.routes.live.LiveSession.__init__', side_effect=fail_open), ThreadPoolExecutor(1) as pool:
            opening = pool.submit(client.post, '/api/live/start', json=start)
            try:
                self.assertTrue(ready.wait(3))
                self.assertEqual(client.post(url, json=job, headers=headers).status_code, 409)
            finally:
                release.set()
            self.assertEqual(opening.result().status_code, 503)
        with patch.object(LiveSession, '_receive', return_value=None):
            opened = client.post('/api/live/start', json=start)
            self.assertEqual(opened.status_code, 201)
            capture = {'X-RC-Capture': opened.json()['capture_id']}
            self.assertEqual(client.post('/api/live/stop', json={'save': True}).status_code, 409)
            self.assertEqual(client.post(url, json=job, headers=headers).status_code, 409)
            client.post('/api/live/stop', json={'save': True}, headers=capture).raise_for_status()
        release.clear()
        try:
            with patch('src.web.services.tracking_jobs.read_frames', side_effect=lambda *a: (release.wait(5), [])[1]):
                work = client.post(url, json=job, headers=headers)
                self.assertEqual(work.status_code, 200)
                self.assertEqual(client.post('/api/live/start', json=start).status_code, 409)
        finally:
            release.set()

    def test_camera_command_rechecks_session_and_releases_lock_on_failure(self):
        from fastapi import HTTPException
        from src.web.routes.live import LiveCamera
        from unittest.mock import Mock
        camera = LiveCamera(None)
        camera.session = Mock(spec=LiveSession)
        capture = 'a' * 24
        with self.assertRaises(HTTPException) as changed:
            with camera.command(capture, expected=object()):
                self.fail('A replaced camera must not receive the command.')
        self.assertEqual(changed.exception.status_code, 409)
        with self.assertRaises(HTTPException) as busy:
            with camera.editing_identities():
                self.fail('An open camera must prevent identity edits.')
        self.assertEqual(busy.exception.status_code, 409)
        with self.assertRaises(HTTPException) as failed:
            with camera.command(capture, expected=camera.session):
                raise ValueError('stale preview')
        camera.session.require_capture.assert_called_with(capture)
        self.assertEqual((failed.exception.status_code, failed.exception.detail), (409, 'stale preview'))
        self.assertFalse(camera.lock.locked())

    def test_touch_slide_and_real_crossing(self):
        line = [(100, 0), (100, 100)]
        for middle, expected in [([100, 85], 0), ([100, 100, 110], 0), ([100, 110], 1), ([105, 110], 1)]:
            points = [(88, 50), *((x, 50) for x in middle), (middle[-1], 130), (155, 130),
                      (95, 130), (45, 130), (45, 80), (45, 50), (45, 50),
                      (65, 50), (75, 50), (85, 50), (100, 50), (110, 50)]
            gate = Gate(line)
            live = [lap[1] for i, p in enumerate(points) if (lap := gate.observe(i/10, p))]
            rows = [dict(frame=i, x=x, y=y, observed=True) for i, (x, y) in enumerate(points)]
            replay = LapDetector(*line).detect_session_laps(rows, 10, world=False)
            self.assertEqual(len(live), expected)
            self.assertEqual(len(replay), expected)
            for duration, lap in zip(live, replay):
                self.assertAlmostEqual(duration, lap.lap_time)

    def test_manual_cars_reorder_and_rename_without_sharing_laps(self):
        with patch('src.live.session.threading.Thread.start'), patch('src.live.session.LiveTracker'), \
                patch.object(LiveSession, '_still', return_value=(None, None)):
            live = LiveSession(self.root, self.key, {'finish': [[0, 0], [1, 1]]}, host='127.0.0.1')
            live._frames.append((0, b''))
            live._cars = [dict(id=i, name='White', laps=[dict(time=i*4)]) for i in (1, 2)]
            live.select_cars(0, 0, [dict(id=i, name='White') for i in (2, 1)])
            self.assertEqual([c['laps'][0]['time'] for c in live._cars], [8, 4])
            live._cars[0]['laps'].append(dict(time=7))
            self.assertEqual(len(live._cars[1]['laps']), 1)
            live.select_cars(0, 0, [dict(id=1, name='Mint'), dict(id=3, name='White')])
            self.assertEqual([c['laps'] for c in live._cars], [[dict(time=4)], []])
            live.select_cars(0, 0, [dict(id=2, name='Return')])
            self.assertEqual([lap['time'] for lap in live._cars[0]['laps']], [8, 7])

    def test_confirmation_undo_and_trashed_profiles(self):
        profile = [[.55, .45], 16]
        run, key, number = timed_run.admit(self.store, None, 0, profile=profile)
        timed_run.finish(self.store, run, 'absent', leaving=[key])
        target = read_history(self.store)[0]['vehicle_id']
        VehicleLibrary(self.workspace, self.key).move([StintMove(stint=key, previous=number, target=target, revision=0)])
        self.assertEqual(self.store.profiles(), [(number, profile)])
        session, version = self.workspace.catalogue.get(self.key)
        trash, _ = self.workspace.catalogue.move_to_trash(session, version, 0)
        self.assertFalse(self.store.profiles())
        self.workspace.catalogue.restore(trash)
        self.assertEqual(self.store.profiles(), [(number, profile)])

    def test_hidden_stints_do_not_consume_the_recent_profile_limit(self):
        profile = [[.55, .45], 16]
        run, key, number = timed_run.admit(self.store, None, 0, profile=profile)
        timed_run.finish(self.store, run, 'stopped', leaving=[key])
        other, key, _ = timed_run.admit(self.store, None, 1, profile=profile)
        keys = [key]
        for _ in range(101):
            _, stint, _ = timed_run.admit(self.store, other, 1, profile=profile)
            keys.append(stint)
        timed_run.finish(self.store, other, 'stopped', leaving=keys)
        session, version = self.workspace.catalogue.get(self.key)
        trash, _ = self.workspace.catalogue.move_to_trash(session, version, 1)
        self.assertEqual(self.store.profiles(), [(number, profile)])
        self.assertEqual(VehicleLibrary(self.workspace, self.key).summary(), dict(stints=1, cars=1))
        self.workspace.catalogue.restore(trash)
        self.assertEqual(len(self.store.profiles()), 100)
        self.assertEqual(VehicleLibrary(self.workspace, self.key).summary(), dict(stints=103, cars=103))

    def test_review_is_restored_by_server_only_for_latest_edit(self):
        profile = [[.55, .45], 16]
        run, key, number = timed_run.admit(self.store, None, 0, review=True, profile=profile)
        timed_run.finish(self.store, run, 'absent', leaving=[key])
        library = VehicleLibrary(self.workspace, self.key)
        target = read_history(self.store)[0]['vehicle_id']
        library.move([StintMove(stint=key, previous=number, target=None, revision=0)])
        self.assertFalse(read_history(self.store)[0]['review'])
        undo = StintMove(stint=key, previous=number+1, target=target, revision=1, undo=True)
        library.move([undo])
        self.assertTrue(read_history(self.store)[0]['review'])
        self.assertFalse(self.store.profiles())
        library.move([StintMove(stint=key, previous=number, target=target, revision=2)])
        self.assertEqual(self.store.profiles(), [(number, profile)])
        with self.assertRaises(Conflict):
            library.move([undo])

    def test_bad_clip_does_not_block_next_clip_or_capture(self):
        run, key, _ = timed_run.admit(self.store, None, 0)
        timed_run.finish(self.store, run, 'stopped', leaving=[key])
        bad = self.store.reserve(run, 0)
        bad.write_bytes(b'broken')
        good = self.store.reserve(run, 1)
        good.write_bytes(b'valid')
        def metadata(path):
            if path == bad:
                raise ValueError('Cannot decode this recording.')
            return dict(frames=3)
        with patch('src.web.services.media.video_metadata', side_effect=metadata):
            with self.assertLogs('src.web.services.practice_store', level='WARNING'):
                self.store.prepare()
            self.store.prepare()
            PracticeStore(self.workspace, self.key).begin_run('all')
        with self.store.catalogue.transaction() as db:
            states = dict(db.execute('SELECT name, state FROM practice_clips'))
        self.assertEqual(states, {bad.name: 'unreadable', good.name: 'saved'})
        self.assertEqual(bad.read_bytes(), b'broken')
        self.assertEqual(self.store.unlinked_clips, [bad.name])

    def test_transient_clip_conflict_is_retried(self):
        run, key, _ = timed_run.admit(self.store, None, 0)
        timed_run.finish(self.store, run, 'stopped', leaving=[key])
        clip = self.store.reserve(run, 0)
        clip.write_bytes(b'valid')
        with self.assertLogs('src.web.services.practice_store', level='WARNING'), \
                patch.object(self.workspace, 'attach', side_effect=Conflict('changed')):
            self.store.prepare()
        self.assertEqual(self.store.unlinked_clips, [clip.name])
        with patch('src.web.services.media.video_metadata', return_value=dict(frames=3)):
            self.store.prepare()
        self.assertEqual(self.store.unlinked_clips, [])
        with self.store.catalogue.transaction() as db:
            self.assertEqual(db.execute('SELECT state FROM practice_clips').fetchone()[0], 'saved')

    def test_report_rechecks_its_link_after_waiting_for_projection(self):
        from contextlib import contextmanager
        from fastapi import HTTPException
        from browser_fixture import seed, measured_run

        root = self.root / 'queued-report'
        measured_run(root, *seed(root))
        media = RecordingStore(root)
        catalogue = ActivityWorkspace(media, 'local').catalogue
        (session, version), = catalogue.activities()
        link = session.runs[0].sources[0].id

        @contextmanager
        def remove_while_waiting():
            catalogue.move_to_trash(session, version, 0)
            yield

        with patch.object(media, 'projection_lock', remove_while_waiting()), \
                patch('src.web.services.result_service.TrackPlane') as plane:
            with self.assertRaises(HTTPException) as denied:
                ResultService(media).measure(media.recording('local', link))
            self.assertEqual(denied.exception.status_code, 404)
            plane.assert_not_called()

    def test_render_failure_preserves_ground_measurements(self):
        (self.media.videos_dir('local') / 'race.mp4').touch()
        key = stub_link(self.media, 'local', frames=11)
        samples = [dict(frame=i, x=10+i, y=10, observed=True, state='tracked') for i in range(11)]
        raw = dict(video=dict(id=key, fps=10, frames=11), start_frame=0, end_frame=10,
                   cars=[dict(id=1, name='red', samples=samples)])
        self.media.atomic_json(self.media.artifact('local', key, 'tracks.json'), raw)
        cal = dict(points=[[0,0],[100,0],[100,100],[0,100]], width=10, height=10)
        self.media.atomic_json(self.media.artifact('local', key, 'calibration.json'), cal)
        with patch('src.web.services.result_service.save_projection', return_value=None), \
                patch('src.web.services.result_service.TrackPlane') as plane, \
                patch('src.web.services.result_service.mask_origin', return_value=None):
            plane.return_value.world.return_value = [1., 1.]
            plane.return_value.finish = []
            plane.return_value.render.side_effect = lambda r, *a, **k: r.update(bird={})
            service = ResultService(self.media)
            ok = service.measure(self.media.recording('local', key))[0]
            def fail_partial(result, *args, **kwargs):
                result['cars'][0]['samples'][0]['bev'] = [5, 5]
                raise OSError('Failed to write JPEG')
            plane.return_value.render.side_effect = fail_partial
            failed = service.measure(self.media.recording('local', key))[0]
        self.assertIn('bird_error', failed)
        self.assertNotIn('bird', failed)
        self.assertEqual(failed['cars'], ok['cars'])
        self.assertEqual(trajectory_csv(ok), trajectory_csv(failed))
