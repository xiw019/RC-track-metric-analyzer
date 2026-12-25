"""Page committed timing history while the camera keeps receiving and writing."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import math
from threading import Event
from unittest.mock import patch

import numpy as np

from practice_clips import rotated_clips
from practice_journal import read_history
from test_vehicle_library import VehicleLibraryCase
from src.domain.activity import ActivitySession
from src.domain.practice import Observation
from src.live.devices import CameraDevice
from src.live.discovery import Discovery
from src.live.session import LiveSession
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.media import video_metadata
from src.web.services.practice_writer import Measurements
import timed_run


class LiveReviewTests(VehicleLibraryCase):
    def setUp(self):
        super().setUp()
        self.key = self.store.session
        self.practice = '/api/practice/' + self.key
        self.laps = self.practice + '/laps'
        self.catalogue = self.workspace.catalogue

    def page(self, **params):
        response = self.client.get(self.laps, params=params)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def start(self):
        device = CameraDevice('Test', '@fake')
        with patch('src.web.routes.live.cameras', return_value=[device]), patch.object(LiveSession, '_receive'):
            response = self.client.post('/api/live/start', json=dict(
                activity_id=self.key, device_id=device.id, automatic='data', scope='all', name='Final'))
        self.assertEqual(response.status_code, 201, response.text)
        live = self.client.app.state.live.session
        self.addCleanup(live.practice.disconnect, 'stopped')
        return live

    def test_saved_timing_needs_no_recording_storage(self):
        run, _, _ = self.add(0)
        videos = self.workspace.home / 'videos'
        if videos.exists():
            videos.rmdir()
        with self.catalogue.transaction(write=True) as db:
            db.execute('DROP TABLE recording_views')
        session, = self.client.get('/api/activities').json()
        self.assertEqual(self.client.get('/api/activities/' + self.key).json(), session)
        timed, = session['runs']
        self.assertEqual((timed['id'], timed['timing'], timed['sources']), (run, True, []))
        self.assertEqual(self.page()['laps'][0]['duration'], 3)
        self.assertFalse(videos.exists())

    def test_empty_and_legacy_reads_do_not_migrate_or_reveal_other_sessions(self):
        self.assertEqual(self.page(), dict(laps=[], more=False))
        self.add(0)
        other = ActivityWorkspace(self.workspace.store, 'other')
        other.catalogue.save(ActivitySession('b' * 24, 'Untimed', date.today()))
        before = other.catalogue.path.read_bytes()
        route = next(r for r in self.client.app.routes if r.path == '/api/practice/{key}/laps')
        user = route.dependant.dependencies[0].call
        with patch.dict(self.client.app.dependency_overrides, {user: lambda: 'other'}):
            self.assertEqual(self.client.get(self.laps).status_code, 404)
            response = self.client.get('/api/practice/' + 'b' * 24 + '/laps')
            self.assertEqual(response.json(), dict(laps=[], more=False))
        self.assertEqual(other.catalogue.path.read_bytes(), before)
        self.catalogue.move_to_trash(*self.catalogue.get(self.key), None)
        self.assertEqual(self.client.get(self.laps).status_code, 404)

    def test_visibility_and_current_identity_are_applied_before_paging(self):
        first, old, car = self.add(100)
        hidden, _, _ = self.add(30)
        middle, middle_stint, other = self.add(20)
        self.add(40, hidden)
        self.add(50, store=self.session('b'))
        last, recent, _ = self.add(0)
        rows = {row['id']: row for row in read_history(self.store)}
        vehicle = rows[old]['vehicle_id']
        self.save_identity(self.url, vehicle=vehicle, name='Copper')
        edit = self.client.patch(self.url, json=dict(changes=[self.change(rows[recent], vehicle)]))
        edit.raise_for_status()
        self.catalogue.move_to_trash(*self.catalogue.get(self.key), 1)
        before = self.catalogue.path.read_bytes()
        page = self.page(limit=2)
        self.assertEqual(page, dict(more=True, laps=[
            dict(cursor=6, run=last, run_name='Run 4', stint=recent, started=0, vehicle=car,
                 name='Copper', number=1, duration=3),
            dict(cursor=3, run=middle, run_name='Run 3', stint=middle_stint, started=20, vehicle=other,
                 name=None, number=1, duration=3)]))
        self.assertEqual(self.catalogue.path.read_bytes(), before)
        self.add(5, last)
        tail = self.page(before=page['laps'][-1]['cursor'], limit=1)
        self.assertEqual(tail, dict(more=False, laps=[
            dict(cursor=1, run=first, run_name='Run 1', stint=old, started=100, vehicle=car,
                 name='Copper', number=1, duration=3)]))
        self.assertEqual(self.page(before=1), dict(more=False, laps=[]))

    def test_default_page_size_and_query_bounds(self):
        _, stint, _ = timed_run.admit(self.store, None, 0)
        for number in range(1, 102):
            self.store.flush(lap=(stint, number, number * 2, 2))
        page = self.page()
        self.assertEqual([row['number'] for row in page['laps']], list(range(101, 76, -1)))
        self.assertTrue(page['more'])
        self.assertEqual(len(self.page(limit=100, before=2**63 - 1)['laps']), 100)
        for params in (dict(before=0), dict(before=-1), dict(before=2**63), dict(before='x'),
                       dict(limit=0), dict(limit=101)):
            with self.subTest(params=params):
                self.assertEqual(self.client.get(self.laps, params=params).status_code, 422)

    def test_active_run_only_exposes_committed_passages(self):
        live = self.start()
        store = live.practice.store
        run = store.run.id
        stint, car = store.admit(5)
        store.start_stream()
        applied, release = Event(), Event()
        apply = Measurements.apply

        def pause(batch, db):
            result = apply(batch, db)
            applied.set()
            if not release.wait(5):
                raise TimeoutError()
            return result

        with patch.object(Measurements, 'apply', pause), ThreadPoolExecutor(1) as pool:
            write = pool.submit(store.flush, lap=(stint, 1, 7.5, 2.5))
            try:
                self.assertTrue(applied.wait(3))
                self.assertEqual(self.page(), dict(laps=[], more=False))
            finally:
                release.set()
            write.result(3)
        self.assertEqual(self.page(), dict(more=False, laps=[
            dict(cursor=1, run=run, run_name='Final', stint=stint, started=5, vehicle=car,
                 name=None, number=1, duration=2.5)]))

    def test_slow_video_probe_does_not_block_live_frames_or_lap_commit(self):
        run, stint, _ = self.add(10.5)
        self.assertEqual(rotated_clips(self.store, run, 10, 2), 2)
        url = f'{self.practice}/runs/{run}/laps/{stint}/1/video'
        live = self.start()
        live.practice.arm([(0, 0), (320, 0), (320, 160), (0, 160)], [(145, 0), (145, 100)])
        entered, release = Event(), Event()

        def paused(path):
            entered.set()
            if not release.wait(8):
                raise TimeoutError()
            return video_metadata(path)

        def drive():
            image = np.zeros((160, 320, 3), np.uint8)
            with patch.object(Discovery, 'detect') as detect:
                for i in range(151):
                    angle = math.pi * i / 30
                    box = (135 + 65 * math.sin(angle), 85 - 55 * math.cos(angle), 20, 16)
                    detect.return_value = [Observation(box, (.9, .1))]
                    live._arrived(i, i / 30, image)
            return self.client.get('/api/live').json()

        with patch('src.web.services.practice_video.video_metadata', paused), ThreadPoolExecutor(2) as pool:
            review = pool.submit(self.client.get, url)
            try:
                self.assertTrue(entered.wait(3))
                status = pool.submit(drive).result(5)
                self.assertEqual((status['state'], status['cars'][0]['count']), ('live', 1))
                self.assertEqual(len(read_history(self.store)[-1]['laps']), 1)
                self.assertFalse(review.done())
            finally:
                release.set()
            self.assertTrue(review.result(5).json()['complete'])

    def test_review_during_capture_does_not_allow_destructive_edits(self):
        run = self.photo_stint(0, (40, 210, 80))
        row, = read_history(self.store)
        confirm = self.change(row, row['vehicle_id'])
        saved = self.client.patch(self.url, json=dict(changes=[confirm]))
        saved.raise_for_status()
        entry, = saved.json()['entries']
        self.assertTrue(entry['in_training'])
        stint = entry['id']
        photo = f'{self.practice}/photos/{stint}'
        jpeg = self.client.get(photo).content
        self.start()
        _, version = self.catalogue.get(self.key)
        for item in ('', '/runs/' + run):
            response = self.client.post(f'/api/activities/{self.key}{item}/trash', json=dict(version=version))
            self.assertEqual(response.status_code, 409)
        response = self.client.patch(self.url, json=dict(changes=[self.change(entry, None)]))
        self.assertEqual(response.status_code, 409)
        withdraw = dict(self.change(entry, row['vehicle_id']), learn=False)
        self.assertEqual(self.client.patch(self.url, json=dict(changes=[withdraw])).status_code, 409)
        response = self.client.delete(photo, params=dict(revision=1, shell_revision=1))
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.client.get(photo).content, jpeg)
        self.assertEqual(self.client.get(self.url).json()['entries'], [entry])
