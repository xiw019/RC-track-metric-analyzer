"""Verify activity lifecycle, recording identity and per view publication."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import call, patch

import cv2
import numpy as np
from fastapi import HTTPException
from fastapi.testclient import TestClient

from run_fixture import publish_tracks, save_setup
from src.auth import UserManager
from src.web.api import create_api
from src.web.services.activity_catalogue import ActivityCatalogue
from src.web.services.recording_store import RecordingStore

DRAFT = dict(name='Thursday', date='2026-12-17', track_name='A Track')


class ActivityApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.home = self.root / 'users' / 'alice'
        users = UserManager(str(self.root / 'users.json'))
        for name in ('alice', 'bobby'):
            users.register(name, 'test-password-123')
        self.open_app()

    def open_app(self):
        self.client = self.enterContext(TestClient(create_api(self.root, serve_frontend=False)))
        self.assertEqual(self.client.get('/api/activities').status_code, 401)
        self.login('alice')

    def login(self, name):
        result = self.client.post('/api/login', json=dict(username=name, password='test-password-123'))
        self.assertEqual(result.status_code, 200)

    def post(self, url, **data):
        response = self.client.post(url, json=data)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def setup_runs(self, count=2):
        activity = self.post('/api/activities', **DRAFT)
        self.url = '/api/activities/' + activity['id']
        self.links = []
        for n in range(count):
            activity = self.post(self.url + '/runs', version=activity['version'], name=f'Run {n}')
            self.links.append(self.url + '/runs/' + activity['runs'][n]['id'] + '/sources')
        return activity

    def recording(self, color=(30, 230, 230)):
        folder = self.home / 'videos'
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / 'A.avi'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 20, (160, 100))
        try:
            for n in range(24):
                image = np.zeros((100, 160, 3), np.uint8)
                cv2.rectangle(image, (20 + n, 40), (40 + n, 55), color, -1)
                writer.write(image)
        finally:
            writer.release()
        self.asset = self.client.get('/api/videos').json()[0]['id']
        return path

    def calibrate(self, body, *links):
        for link in links:
            headers = self.track_headers(link)
            self.client.put('/api/videos/' + link + '/calibration', json=body, headers=headers).raise_for_status()

    def test_session_reference_expires_when_its_calibration_disappears(self):
        self.recording()
        body = dict(points=[[20, 20], [140, 20], [140, 80], [20, 80]], width=6, height=3,
                    drive_mask=dict(outer=[[7, 13.5], [13, 13.5], [13, 15], [11, 15], [11, 16.5], [7, 16.5]]))
        activity = self.post('/api/activities', **DRAFT)
        key = activity['id']
        for version in (1, 2):
            activity = self.post('/api/activities/' + key + '/runs/import',
                                 asset_id=self.asset, version=version)
        a, b = (run['sources'][0]['id'] for run in activity['runs'])
        self.calibrate(body, a, b)
        base = f'/api/track-library/matches/{key}/'
        token = self.client.get(base + a).json()['token']
        self.assertEqual(self.client.post(base + a, json=dict(token=token, action='remember')).status_code, 200)
        result = self.client.get(base + b).json()
        self.assertEqual(result['status'], 'review')
        save_setup(RecordingStore(self.root), 'alice', a, calibration=None)
        stale = dict(token=result['token'], action='confirm')
        self.assertEqual(self.client.post(base + b, json=stale).status_code, 409)
        result = self.client.get(base + b).json()
        self.assertTrue(result['outdated'])
        self.assertFalse(result['candidates'])
        replacement = dict(token=result['token'], action='remember')
        self.assertEqual(self.client.post(base + b, json=replacement).status_code, 200)

    def test_assisted_review_is_scoped_read_only_and_rejects_stale_decisions(self):
        self.recording()
        body = dict(points=[[20, 20], [140, 20], [140, 80], [20, 80]], width=6, height=3,
                    drive_mask=dict(outer=[[7, 13.5], [13, 13.5], [13, 15], [11, 15], [11, 16.5], [7, 16.5]]))
        base = '/api/track-library'
        venue = self.post(base, name='Club')
        layouts = base + '/' + venue['id'] + '/layouts'
        layout = self.post(layouts, name='Sprint')['layouts'][0]
        revisions = layouts + '/' + layout['id'] + '/revisions'
        outline = [[0, 0], [6, 0], [6, 1.5], [4, 1.5], [4, 3], [0, 3]]
        pin = self.post(revisions, outer=outline)['layouts'][0]['revisions'][0]['id']
        session = self.post('/api/activities', **DRAFT, track_revision_id=pin)
        key = session['id']
        session = self.post('/api/activities/' + key + '/runs/import', asset_id=self.asset, version=1)
        source = session['runs'][0]['sources'][0]['id']
        self.calibrate(body, source)
        url = f'{base}/matches/{key}/{source}'
        registration = f'{base}/registrations/{key}/{pin}/{source}'
        result = self.client.get(url).json()
        self.assertEqual(result['status'], 'review', result)
        self.assertEqual(result['candidates'][0]['id'], pin)
        self.assertIsNone(self.client.get(registration).json()['saved'])
        decision = dict(token=result['token'], action='decline')
        self.assertEqual(self.client.post(url, json=decision).status_code, 200)
        self.assertIsNone(self.client.get(registration).json()['saved'])
        decision['action'] = 'confirm'
        self.assertEqual(self.client.post(url, json=decision).status_code, 409)
        decision['token'] = self.client.get(url).json()['token']
        self.assertEqual(self.client.post(url, json=decision).status_code, 200)
        saved = self.client.get(registration).json()['saved']
        self.assertEqual(saved['method'], 'reviewed_outline')
        self.assertEqual(self.client.post(url, json=decision).status_code, 409)
        self.assertEqual(self.client.get('/api/activities/' + key).json(), session)
        decision['token'] = self.client.get(url).json()['token']
        self.post(revisions, outer=outline)
        self.assertEqual(self.client.post(url, json=decision).status_code, 409)
        tied = self.client.get(url).json()
        self.assertEqual(tied['status'], 'ambiguous')
        self.assertEqual(self.client.post(url, json=dict(decision, token=tied['token'])).status_code, 409)
        self.login('bobby')
        self.assertEqual(self.client.get(url).status_code, 404)

    def test_manual_camera_review_pins_inputs_and_appends_only_on_confirmation(self):
        self.recording()
        body = dict(points=[[20, 20], [140, 20], [140, 80], [20, 80]], width=6, height=3)
        base = '/api/track-library'
        venue = self.post(base, name='Club')
        layouts = base + '/' + venue['id'] + '/layouts'
        layout = self.post(layouts, name='Oval')['layouts'][0]
        revisions = layouts + '/' + layout['id'] + '/revisions'
        outline = [[0, 0], [6, 0], [6, 3], [0, 3]]
        pin = self.post(revisions, outer=outline)['layouts'][0]['revisions'][0]['id']
        session = self.post('/api/activities', **DRAFT, track_revision_id=pin)
        activity = '/api/activities/' + session['id']
        for version in (1, 2):
            session = self.post(activity + '/runs/import', asset_id=self.asset, version=version)
        first, second = (run['sources'][0]['id'] for run in session['runs'])
        self.calibrate(body, first, second)
        prefix = f"{base}/registrations/{session['id']}/{pin}/"
        url = prefix + first
        opened = self.client.get(url)
        self.assertEqual(opened.status_code, 200, opened.text)
        state = opened.json()
        self.assertIsNone(state['saved'])
        pairs = [dict(local=[x+7, y+13.5], target=[x, y]) for x, y in outline]
        data = dict(source_key=state['source_key'], plane_key=state['bird']['planeKey'],
                    previous_id=None, anchors=pairs[:3], checks=pairs[3:])
        preview = self.client.post(url + '/preview', json=data)
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertIsNone(self.client.get(url).json()['saved'])
        self.assertEqual(self.client.post(url, json=dict(data, checks=[])).status_code, 422)
        outside = dict(local=[0, 0], target=[0, 3])
        self.assertEqual(self.client.post(url, json=dict(data, checks=[outside])).status_code, 422)
        self.assertEqual(self.client.post(prefix + second, json=data).status_code, 409)
        self.assertEqual(self.client.get(prefix + self.asset).status_code, 404)
        saved = self.post(url, **data)
        self.assertEqual(saved['alignment'], preview.json())
        self.assertEqual(saved['interval'], [0, 23])
        self.assertEqual(saved['asset_id'], self.asset)
        self.assertEqual(self.client.post(url, json=data).status_code, 409)
        self.assertIsNone(self.client.get(prefix + second).json()['saved'])
        self.open_app()
        self.assertEqual(self.client.get(url).json()['saved'], saved)
        self.login('bobby')
        self.assertEqual(self.client.get(url).status_code, 404)
        self.login('alice')
        data['previous_id'] = saved['id']
        body['width'] = 6.1
        video = '/api/videos/' + first
        headers = {'X-RC-Setup': self.client.get(video).headers['X-RC-Setup']}
        self.client.put(video + '/calibration', json=body, headers=headers).raise_for_status()
        stale = self.client.get(url).json()
        self.assertTrue(stale['stale'])
        self.assertIsNone(stale['saved'])
        self.assertEqual(self.client.post(url, json=data).status_code, 409)
        data.update(source_key=stale['source_key'], plane_key=stale['bird']['planeKey'])
        with ThreadPoolExecutor(2) as pool:
            writes = [pool.submit(self.client.post, url, json=data) for _ in range(2)]
            self.assertEqual(sorted(f.result(timeout=10).status_code for f in writes), [201, 409])
        with sqlite3.connect(self.home / 'tracks.sqlite3') as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM registrations').fetchone()[0], 2)
        db.close()
        self.assertTrue(self.client.put(activity, json=dict(DRAFT, version=session['version'])).is_success)
        self.assertEqual(self.client.get(url).status_code, 409)

    def test_default_run_names_are_local_stable_and_skip_existing_names(self):
        self.setup_runs(0)
        runs = self.url + '/runs'
        first = self.post(runs, version=1, notes='Initial setup')
        self.assertEqual(first['runs'][0]['name'], 'Run 1')
        self.assertEqual(first['runs'][0]['notes'], 'Initial setup')
        self.assertEqual(self.client.post(runs, json=dict(version=1)).status_code, 409)
        second = self.post(runs, version=2, name='   ')
        self.assertEqual(second['runs'][1]['name'], 'Run 2')
        third = self.post(runs, version=3, name='  run 4  ')
        order = [r['id'] for r in reversed(third['runs'])]
        response = self.client.put(self.url + '/order', json=dict(version=4, ids=order))
        self.assertEqual(response.status_code, 200)
        saved = self.post(runs, version=5, name='')
        self.assertEqual([r['name'] for r in saved['runs']], ['run 4', 'Run 2', 'Run 1', 'Run 5'])
        self.assertEqual(self.client.put(runs + '/' + order[0], json=dict(version=6, name='')).status_code, 422)
        self.open_app()
        self.assertEqual(self.client.get(self.url).json(), saved)
        self.setup_runs(0)
        self.assertEqual(self.post(self.url + '/runs', version=1)['runs'][0]['name'], 'Run 1')

    def test_activity_library_versions_track_changes_per_owner(self):
        events, tracks = 'X-Events-Version', 'X-Tracks-Version'
        plain = self.client.get('/api/activities')
        self.assertNotIn(events, plain.headers)
        self.assertNotIn(tracks, plain.headers)

        def versions():
            response = self.client.get('/api/activities', headers={'X-Check-Libraries': '1'})
            self.assertEqual(response.json(), plain.json())
            for path, header in (('/api/events', events), ('/api/track-library', tracks)):
                self.assertTrue(response.headers.get(header), header)
                self.assertEqual(self.client.get(path).headers.get(header), response.headers[header])
            return response.headers[events], response.headers[tracks]

        empty_events, empty_tracks = versions()
        event = self.post('/api/events', name='Club')
        created, unchanged = versions()
        self.assertNotEqual(created, empty_events)
        self.assertEqual(unchanged, empty_tracks)
        edit = self.client.put('/api/events/' + event['id'], json=dict(version=1, name='Race day'))
        self.assertEqual(edit.status_code, 200)
        renamed, unchanged = versions()
        self.assertNotEqual(renamed, created)
        self.assertEqual(unchanged, empty_tracks)

        venue = self.post('/api/track-library', name='Club')
        layouts = '/api/track-library/' + venue['id'] + '/layouts'
        venue_version = versions()[1]
        layout = self.post(layouts, name='Oval')['layouts'][0]
        layout_version = versions()[1]
        self.post(layouts + '/' + layout['id'] + '/revisions', outer=[[0, 0], [8, 0], [8, 4], [0, 4]])
        unchanged, published = versions()
        self.assertEqual(unchanged, renamed)
        self.assertEqual(len({empty_tracks, venue_version, layout_version, published}), 4)
        self.login('bobby')
        other_events, other_tracks = versions()
        self.assertNotIn(other_events, (empty_events, renamed))
        self.assertNotIn(other_tracks, (empty_tracks, published))
        self.login('alice')
        self.assertEqual(versions(), (renamed, published))

    def test_busy_track_library_omits_only_its_version(self):
        self.post('/api/track-library', name='Club')
        with closing(sqlite3.connect(self.home / 'tracks.sqlite3')) as db:
            db.execute('BEGIN EXCLUSIVE')
            response = self.client.get('/api/activities', headers={'X-Check-Libraries': '1'})
        self.assertEqual(response.status_code, 200)
        self.assertIn('X-Events-Version', response.headers)
        self.assertNotIn('X-Tracks-Version', response.headers)

    def test_damaged_track_library_does_not_block_activity_version_check(self):
        activity = self.setup_runs(1)
        path = self.home / 'tracks.sqlite3'
        path.write_bytes(b'damaged')
        response = self.client.get('/api/activities', headers={'X-Check-Libraries': '1'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [activity])
        version = self.client.get('/api/events').headers['X-Events-Version']
        self.assertEqual(response.headers['X-Events-Version'], version)
        self.assertNotIn('X-Tracks-Version', response.headers)
        self.assertEqual(self.client.get('/api/track-library').status_code, 500)
        self.assertEqual(path.read_bytes(), b'damaged')

    def test_event_membership_order_rename_and_reopen(self):
        event = self.post('/api/events', name='Club')
        activity = self.setup_runs(3)
        self.assertIsNone(activity['event_id'])
        body = dict(DRAFT, event_id=event['id'], version=activity['version'], notes='Warm up')
        renamed = self.client.put(self.url, json=body).json()
        self.assertEqual(renamed['id'], activity['id'])
        self.assertEqual(self.client.put(self.url, json=body).status_code, 409)
        ids = [r['id'] for r in reversed(renamed['runs'])]
        order = dict(version=renamed['version'], ids=ids)
        self.assertEqual(self.client.put(self.url + '/order', json=dict(order, ids=ids[:2])).status_code, 422)
        saved = self.client.put(self.url + '/order', json=order).json()
        self.assertEqual([r['id'] for r in saved['runs']], ids)
        self.open_app()
        self.assertEqual(self.client.get(self.url).json(), saved)
        self.assertEqual(self.client.get('/api/events').json(), [event])
        renamed_event = self.client.put('/api/events/' + event['id'], json=dict(version=1, name='Race day')).json()
        self.assertEqual((renamed_event['id'], renamed_event['name']), (event['id'], 'Race day'))
        self.login('bobby')
        self.assertEqual(self.client.get(self.url).status_code, 404)
        self.assertEqual(self.client.get('/api/events').json(), [])
        self.assertEqual(self.client.post('/api/activities', json=dict(DRAFT, event_id=event['id'])).status_code, 404)

    def test_revision_pin_survives_another_map_publication(self):
        track = self.post('/api/track-library', name='A Track')
        url = '/api/track-library/' + track['id'] + '/layouts'
        layout = self.post(url, name='Carpet')['layouts'][0]
        revisions = url + '/' + layout['id'] + '/revisions'
        shape = [[0, 0], [8, 0], [8, 4], [0, 4]]
        pin = self.post(revisions, outer=shape)['layouts'][0]['revisions'][0]['id']
        body = dict(DRAFT, track_revision_id=pin)
        session = self.post('/api/activities', **body)
        self.post(revisions, outer=shape)
        self.assertEqual(self.client.get('/api/activities/' + session['id']).json()['track_revision_id'], pin)
        self.login('bobby')
        self.assertEqual(self.client.post('/api/activities', json=body).status_code, 404)

    def test_concurrent_writers_and_interrupted_association(self):
        self.recording()
        activity = self.setup_runs(1)
        body = dict(version=activity['version'], asset_id=self.asset)
        db = ActivityCatalogue(self.home).path
        with sqlite3.connect(db) as conn:
            conn.execute("""CREATE TRIGGER fail BEFORE INSERT ON recording_views
                            BEGIN SELECT RAISE(ABORT, 'disk full'); END""")
        conn.close()
        self.assertEqual(self.client.post(self.links[0], json=body).status_code, 503)
        self.assertEqual(self.client.get(self.url).json(), activity)
        self.assertEqual(list((self.home / 'studio').iterdir()), [])
        with ThreadPoolExecutor(2) as pool:
            def save(name):
                return self.client.put(self.url, json=dict(DRAFT, version=body['version'], name=name)).status_code
            self.assertEqual(sorted(pool.map(save, ['One', 'Two'])), [200, 409])

    def test_explicit_adoption_source_stamps_and_unavailable_archive(self):
        original = self.recording()
        self.assertEqual(self.client.get('/api/activities').json(), [])
        self.setup_runs(1)
        body = dict(version=2, asset_id=self.asset)
        session = self.post(self.links[0], **body)
        self.assertEqual(self.post(self.links[0], **body), session)
        key = session['runs'][0]['sources'][0]['id']
        self.assertNotEqual(self.asset, key)
        self.assertEqual(len(self.client.get('/api/videos').json()), 1)
        self.login('bobby')
        self.assertEqual(self.client.get('/api/videos/' + key).status_code, 404)
        self.login('alice')
        original.write_bytes(b'replacement')
        self.assertEqual(self.client.get('/api/videos/' + key).status_code, 404)
        original.unlink()
        self.assertFalse(self.client.get(self.url).json()['runs'][0]['sources'][0]['available'])

    def test_mixed_catalogue_checks_only_linked_files_and_current_view_reports(self):
        plain = self.setup_runs(1)
        plain_url = self.url
        original = self.recording()
        self.setup_runs()
        linked = self.post(self.links[0], asset_id=self.asset, version=3)
        linked = self.post(self.links[1], asset_id=self.asset, version=linked['version'])
        first, second = (run['sources'][0] for run in linked['runs'])
        publish_tracks(RecordingStore(self.root), 'alice', second['id'], dict(
            video=dict(id=second['id'], fps=20), start_frame=0, end_frame=1, cars=[]))
        db = ActivityCatalogue(self.home).path
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute('UPDATE recording_views SET size=size+1 WHERE id=?', (first['id'],))
        first['available'] = False
        second['tracked'] = True

        unrelated = original.with_name('Unlinked.avi')
        unrelated.touch()
        stat = Path.stat

        def checked_stat(path, *args, **kwargs):
            self.assertNotEqual(path, unrelated)
            return stat(path, *args, **kwargs)

        with patch.object(Path, 'stat', checked_stat):
            self.assertEqual(self.client.get('/api/activities').json(), [linked, plain])
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute('DELETE FROM analysis WHERE source=?', (second['id'],))
            second['tracked'] = False
            self.assertEqual(self.client.get(self.url).json(), linked)

        # The binding remains visible when the media directory is offline.
        original.parent.rename(self.home / 'offline')
        original.parent.touch()
        second['available'] = False
        self.assertEqual(self.client.get(self.url).json(), linked)
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute('DELETE FROM recording_views WHERE id=?', (second['id'],))
        for url in (self.url, '/api/activities'):
            self.assertEqual(self.client.get(url).status_code, 503)
        with closing(sqlite3.connect(db)) as conn:
            conn.execute('DROP TABLE recording_views')
        self.assertEqual(self.client.get(plain_url).json(), plain)

    def track_headers(self, key):
        recording = RecordingStore(self.root).recording('alice', key)
        return {'X-RC-Tracks': recording.tracks_version(), 'X-RC-Setup': recording.setup().version}

    def publication(self, key):
        """The current analysis of a link and the report the editor reads from it."""
        version = RecordingStore(self.root).recording('alice', key).tracks_version()
        return version, self.client.get('/api/videos/' + key + '/results').raise_for_status().content

    def track(self, key, frame, **options):
        url = '/api/videos/' + key
        car = dict(id=1, name='Amber', bbox=[20 + frame, 40, 20, 15])
        reply = self.client.post(url + '/track', headers=self.track_headers(key),
                                 json=dict(frame=frame, cars=[car], bidirectional=False, **options))
        self.assertEqual(reply.status_code, 200, reply.text)
        for _ in range(200):
            job = self.client.get('/api/jobs/' + reply.json()['id']).json()
            if job['status'] not in ('queued', 'running'):
                break
            time.sleep(.025)
        self.assertEqual(job['status'], 'done', job)
        return self.client.get(url + '/results').json()

    def test_old_default_end_uses_visible_frames_without_rewriting_the_link(self):
        self.recording()
        self.setup_runs(2)
        with patch('src.web.services.media.video_metadata', return_value=dict(frames=31)):
            linked = self.post(self.links[0], version=3, asset_id=self.asset, start_frame=4)
            linked = self.post(self.links[1], version=4, asset_id=self.asset, start_frame=4, end_frame=30)
        implicit, explicit = [run['sources'][0]['id'] for run in linked['runs']]
        url = '/api/videos/' + implicit
        info = self.client.get(url).json()
        self.assertEqual((info['frames'], info['source_start'], info['source_end']), (24, 4, 23))
        self.assertEqual(self.post(self.links[0], version=3, asset_id=self.asset, start_frame=4), linked)
        self.assertEqual(self.track(implicit, 4)['end_frame'], 23)
        previous = self.publication(implicit)
        car = dict(id=1, name='Amber', bbox=[24, 40, 20, 15])
        for start, end in ((3, 23), (4, 24), (23, 30)):
            reply = self.client.post(url + '/track', json=dict(frame=start, end_frame=end, cars=[car]))
            self.assertEqual(reply.status_code, 422)
        pinned = '/api/videos/' + explicit
        self.assertEqual(self.track(explicit, 4, end_frame=17)['end_frame'], 17)
        self.assertEqual(self.client.get(pinned).json()['source_end'], 23)
        self.assertEqual(self.client.post(pinned + '/track', json=dict(frame=4, cars=[car])).status_code, 422)
        self.assertEqual(self.client.get(pinned + '/results').json()['end_frame'], 17)
        self.assertEqual(self.publication(implicit), previous)
        with closing(sqlite3.connect(ActivityCatalogue(self.home).path)) as db:
            self.assertEqual(dict(db.execute('SELECT id, last FROM recording_views')), {implicit: 30, explicit: 30})

    def test_damaged_catalogue_preserves_discovery_but_blocks_analysis(self):
        self.recording()
        self.setup_runs(1)
        linked = self.post(self.links[0], version=2, asset_id=self.asset)
        view = linked['runs'][0]['sources'][0]['id']
        self.track(view, 0)
        recording = RecordingStore(self.root).recording('alice', view)
        tracks = recording.tracks_file(recording.analysis().id)
        original = tracks.read_bytes()
        catalogue = ActivityCatalogue(self.home).path
        catalogue.write_bytes(b'damaged')
        self.assertEqual(self.client.get('/api/activities').status_code, 503)
        self.assertEqual(self.client.get('/api/videos').json(), [dict(id=self.asset, name='A.avi')])
        for key in (view, self.asset):
            self.assertEqual(self.client.get('/api/videos/' + key + '/results').status_code, 503)
        self.assertEqual(catalogue.read_bytes(), b'damaged')
        self.assertEqual(tracks.read_bytes(), original)

    def seed_unowned_files(self):
        path = self.home / 'studio' / self.asset
        path.mkdir(parents=True)
        (path / 'tracks.json').write_text(json.dumps(dict(video=dict(id=self.asset), cars=[])))

    def test_studio_requires_run_sources_and_has_no_archive_routes(self):
        self.recording()
        self.seed_unowned_files()
        app = self.client.app
        self.assertEqual(self.client.get('/api/videos').json(), [dict(id=self.asset, name='A.avi')])
        self.assertFalse(any('/sessions' in route.path for route in app.routes))
        raw = '/api/videos/' + self.asset
        for url in ('/api/sessions', raw, raw + '/results', raw + '/export/json', raw + '/export/csv'):
            self.assertEqual(self.client.get(url).status_code, 404, url)
        car = dict(id=1, name='Amber', bbox=[20, 40, 20, 15])
        reply = self.client.post(raw + '/track', json=dict(frame=0, cars=[car], bidirectional=False))
        self.assertEqual(reply.status_code, 404)
        self.assertEqual(self.client.patch(raw + '/cars/1', json={'name': 'Wrong'}).status_code, 404)
        self.assertEqual(self.client.put(raw + '/calibration', json={}).status_code, 404)
        self.assertEqual(self.client.get('/api/jobs').json(), [])
        item = self.post('/api/activities/import', name='Session 1', date=DRAFT['date'], asset_id=self.asset)
        source = item['runs'][0]['sources'][0]
        self.assertFalse(source['tracked'])
        self.assertEqual(self.track(source['id'], 1)['video']['id'], source['id'])

    def test_import_creates_one_session_run_and_view_without_old_results(self):
        self.recording()
        self.seed_unowned_files()
        studio = self.home / 'studio'
        original = studio / self.asset
        np.savez(original / 'alignment.npz', key='original')
        previous = {p: p.read_bytes() for p in original.iterdir() if p.is_file()}
        body = dict(name='Session 1', date='2026-12-17', asset_id=self.asset)
        item = self.post('/api/activities/import', **body)
        self.assertEqual((item['name'], item['date'], item['version']), ('Session 1', body['date'], 1))
        run, = item['runs']
        self.assertEqual(run['name'], 'Run 1')
        link, = run['sources']
        self.assertEqual(link['asset_id'], self.asset)
        self.assertFalse(link['tracked'])
        folder = studio / link['id']
        self.assertEqual(list(folder.iterdir()), [])
        recording = RecordingStore(self.root).recording('alice', link['id'])
        self.assertEqual((recording.setup().version, recording.analysis()), ('0', None))
        self.assertEqual(self.client.get('/api/videos/' + link['id'] + '/results').status_code, 404)
        self.assertEqual({p: p.read_bytes() for p in previous}, previous)
        self.track(link['id'], 1)
        measured = self.publication(link['id'])
        self.open_app()
        reopened, = self.client.get('/api/activities').json()
        self.assertTrue(reopened['runs'][0]['sources'][0]['tracked'])
        self.assertEqual(self.publication(link['id']), measured)
        self.assertEqual({p: p.read_bytes() for p in previous}, previous)
        self.login('bobby')
        self.assertEqual(self.client.post('/api/activities/import', json=body).status_code, 404)
        self.assertEqual(self.client.get('/api/activities').json(), [])

    def test_run_import_rolls_back_the_session_and_view_then_retries(self):
        self.recording()
        self.setup_runs(1)
        before = self.post(self.links[0], version=2, asset_id=self.asset)
        url = self.url + '/runs/import'
        body = dict(version=before['version'], asset_id=self.asset)
        original = before['runs'][0]['sources'][0]['id']
        studio = self.home / 'studio'
        db = ActivityCatalogue(self.home).path
        conn = sqlite3.connect(db)
        self.addCleanup(conn.close)
        with conn:
            conn.execute("""CREATE TRIGGER fail AFTER INSERT ON recording_views
                            BEGIN SELECT RAISE(ABORT, 'disk full'); END""")
        self.assertEqual(self.client.post(url, json=body).status_code, 503)
        self.assertEqual(self.client.get(self.url).json(), before)
        self.assertEqual([p.name for p in studio.iterdir()], [original])
        with conn:
            self.assertEqual(conn.execute('SELECT id FROM recording_views').fetchall(), [(original,)])
            conn.execute('DROP TRIGGER fail')
        saved = self.post(url, **body)
        self.assertEqual(saved['version'], before['version'] + 1)
        previous, added = saved['runs']
        self.assertEqual(previous, before['runs'][0])
        self.assertEqual(added['name'], 'Run 2')
        source, = added['sources']
        self.assertNotEqual(source['id'], original)
        self.assertEqual(source['asset_id'], self.asset)
        self.assertTrue(source['available'])
        self.assertFalse(source['tracked'])
        self.assertEqual(self.client.post(url, json=body).status_code, 409)
        self.open_app()
        self.assertEqual(self.client.get(self.url).json(), saved)

    def test_run_import_rejects_missing_unreadable_and_foreign_recordings(self):
        self.recording()
        before = self.setup_runs(0)
        url = self.url + '/runs/import'
        body = dict(version=before['version'], asset_id=self.asset)
        self.assertEqual(self.client.post(url, json=dict(version=1)).status_code, 422)
        self.assertEqual(self.client.post(url, json=dict(body, asset_id='0' * 24)).status_code, 404)
        with patch('src.web.services.media.video_metadata', return_value={'frames': 1}):
            self.assertEqual(self.client.post(url, json=body).status_code, 422)
        self.assertEqual(self.client.get(self.url).json(), before)
        self.login('bobby')
        self.assertEqual(self.client.post(url, json=body).status_code, 404)
        other = self.setup_runs(0)
        self.assertEqual(self.client.post(self.url + '/runs/import', json=body).status_code, 404)
        self.assertEqual(self.client.get(self.url).json(), other)

    def test_concurrent_run_imports_publish_only_one_complete_run(self):
        self.recording()
        session = self.setup_runs(0)
        body = dict(version=session['version'], asset_id=self.asset)
        url = self.url + '/runs/import'
        with ThreadPoolExecutor(2) as pool:
            replies = list(pool.map(lambda _: self.client.post(url, json=body), range(2)))
        self.assertEqual(sorted(r.status_code for r in replies), [201, 409])
        saved = self.client.get(self.url).json()
        self.assertEqual(saved['version'], 2)
        run, = saved['runs']
        self.assertEqual(run['name'], 'Run 1')
        source, = run['sources']
        self.assertEqual([p.name for p in (self.home / 'studio').iterdir()], [source['id']])

    def test_import_failure_leaves_no_empty_session_or_view(self):
        self.recording()
        self.setup_runs(0)
        with sqlite3.connect(ActivityCatalogue(self.home).path) as db:
            db.execute("""CREATE TRIGGER fail BEFORE INSERT ON recording_views
                          BEGIN SELECT RAISE(ABORT, 'disk full'); END""")
        db.close()
        before = self.client.get('/api/activities').json()
        body = dict(name='Session 1', date='2026-12-17', asset_id=self.asset)
        self.assertEqual(self.client.post('/api/activities/import', json=body).status_code, 503)
        self.assertEqual(self.client.get('/api/activities').json(), before)
        self.assertFalse(list((self.home / 'studio').iterdir()))

    def test_same_filename_replacement_cannot_supply_setup_to_any_new_source(self):
        path = self.recording()
        before, asset = path.read_bytes(), self.asset
        self.seed_unowned_files()
        studio = self.home / 'studio'
        original = studio / asset
        line = dict(finish=[[10, 20], [20, 30]], reference=9)
        calibration = dict(line, points=[[20, 20], [140, 20], [140, 80], [20, 80]], width=6, height=3)
        for name, data in [('calibration', calibration), ('timing', line), ('lens', {}), ('floor', {})]:
            (original / f'{name}.json').write_text(json.dumps(data))
        np.savez(original / 'alignment.npz', key='original')
        stale = {p: p.read_bytes() for p in original.iterdir()}

        self.recording(color=(255, 0, 0))
        self.assertNotEqual(path.read_bytes(), before)
        self.assertEqual(self.asset, asset)
        session = self.post('/api/activities/import', name='Race', date=DRAFT['date'], asset_id=asset)
        url = '/api/activities/' + session['id']
        session = self.post(url + '/runs/import', asset_id=asset, version=session['version'])
        attach = url + '/runs/' + session['runs'][0]['id'] + '/sources'
        session = self.post(attach, asset_id=asset, end_frame=11, version=session['version'])
        links = [link['id'] for run in session['runs'] for link in run['sources']]
        self.assertEqual(len(set(links)), 3)
        for link in links:
            self.assertEqual(list((studio / link).iterdir()), [])
            metadata = self.client.get('/api/videos/' + link).raise_for_status().json()
            for field in ('calibration', 'timing', 'lens', 'grid'):
                self.assertIsNone(metadata[field])
        self.calibrate(calibration, links[0])
        for link in links[1:]:
            self.assertIsNone(self.client.get('/api/videos/' + link).json()['calibration'])
        self.assertEqual({p: p.read_bytes() for p in original.iterdir()}, stale)

    def test_trash_restores_source_identity_reports_and_latest_session_edits(self):
        raw = self.recording()
        original = raw.read_bytes()
        self.setup_runs(2)
        self.post(self.links[0], version=3, asset_id=self.asset)
        saved = self.post(self.links[1], version=4, asset_id=self.asset)
        first, second = saved['runs']
        video = '/api/videos/' + first['sources'][0]['id']
        self.track(first['sources'][0]['id'], 0)
        report = self.client.get(video + '/results')
        self.assertEqual(report.status_code, 200)
        deleted = self.client.post(self.url + '/runs/' + first['id'] + '/trash', json=dict(version=5))
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json()['session'], dict(saved, version=6, runs=[second]))
        self.assertEqual(self.client.get(video).status_code, 404)
        self.assertEqual(self.client.get('/api/videos/' + second['sources'][0]['id']).status_code, 200)
        self.assertEqual(self.client.post(self.url + '/trash', json=dict(version=5)).status_code, 409)
        self.post(self.url + '/runs', version=6, name='Afternoon')
        parent = self.client.post(self.url + '/trash', json=dict(version=7)).json()
        self.assertIsNone(parent['session'])
        self.assertEqual(self.client.get('/api/activities').json(), [])
        self.assertEqual(self.client.get(self.url).status_code, 404)
        self.open_app()
        trash = '/api/activity-trash'
        items = self.client.get(trash).json()
        self.assertEqual([item['run_name'] for item in items], [None, first['name']])
        restore_run = trash + '/' + deleted.json()['id'] + '/restore'
        restore_session = trash + '/' + parent['id'] + '/restore'
        self.login('bobby')
        self.assertEqual(self.client.get(trash).json(), [])
        self.assertEqual(self.client.post(restore_session).status_code, 404)
        self.login('alice')
        self.assertEqual(self.client.post(restore_run).status_code, 409)
        self.assertEqual(self.client.post(restore_session).json()['version'], 8)
        restored = self.client.post(restore_run).json()
        self.assertEqual(restored['version'], 9)
        self.assertEqual(restored['runs'][0]['id'], first['id'])
        self.assertTrue(restored['runs'][0]['sources'][0]['tracked'])
        self.assertEqual(restored['runs'][1], second)
        self.assertEqual(restored['runs'][2]['name'], 'Afternoon')
        self.assertEqual(self.client.get(video + '/results').json(), report.json())
        self.assertEqual(raw.read_bytes(), original)
        self.assertEqual(self.client.post(restore_run).status_code, 404)
        self.assertEqual(self.client.get(trash).json(), [])

    def test_trash_and_restore_roll_back_on_database_failure(self):
        self.recording()
        self.setup_runs(1)
        before = self.post(self.links[0], version=2, asset_id=self.asset)
        conn = sqlite3.connect(ActivityCatalogue(self.home).path)
        self.addCleanup(conn.close)
        with conn:
            conn.execute("""CREATE TRIGGER fail BEFORE INSERT ON activity_trash
                            BEGIN SELECT RAISE(ABORT, 'disk full'); END""")
        self.assertEqual(self.client.post(self.url + '/trash', json=dict(version=3)).status_code, 503)
        self.assertEqual(self.client.get(self.url).json(), before)
        with conn:
            conn.execute('DROP TRIGGER fail')
            conn.execute("""CREATE TRIGGER fail BEFORE DELETE ON activity_trash
                            BEGIN SELECT RAISE(ABORT, 'disk full'); END""")
        entry = self.client.post(self.url + '/trash', json=dict(version=3)).json()['id']
        restore = '/api/activity-trash/' + entry + '/restore'
        self.assertEqual(self.client.post(restore).status_code, 503)
        self.assertEqual(self.client.get(self.url).status_code, 404)
        self.assertEqual(self.client.get('/api/activity-trash').json()[0]['id'], entry)
        with conn:
            conn.execute('DROP TRIGGER fail')
        self.assertEqual(self.client.post(restore).json(), dict(before, version=4))

    def test_concurrent_trash_of_empty_run_has_one_winner(self):
        saved = self.setup_runs(1)
        url = self.url + '/runs/' + saved['runs'][0]['id'] + '/trash'
        with ThreadPoolExecutor(2) as pool:
            replies = list(pool.map(lambda _: self.client.post(url, json=dict(version=2)), range(2)))
        self.assertEqual(sorted(r.status_code for r in replies), [200, 409])
        self.assertEqual(len(self.client.get('/api/activity-trash').json()), 1)
        self.assertEqual(self.client.get(self.url).json(), dict(saved, version=3, runs=[]))

    def test_cancel_linked_run_keeps_original_and_last_publication(self):
        self.recording()
        self.setup_runs(1)
        self.seed_unowned_files()
        linked = self.post(self.links[0], version=2, asset_id=self.asset)
        source = linked['runs'][0]['sources'][0]
        self.assertFalse(source['tracked'])
        view = source['id']
        self.track(view, 0)
        original = self.home / 'studio' / self.asset / 'tracks.json'
        previous = original.read_bytes(), self.publication(view)
        entered = threading.Event()

        def pause(path, result, cancel, *args, **kwargs):
            entered.set()
            self.assertTrue(cancel.wait(5))

        with patch('src.web.services.tracking_jobs.review_gaps', pause):
            car = dict(id=1, name='Red', bbox=[21, 40, 20, 15])
            start = self.client.post('/api/videos/' + view + '/track', headers=self.track_headers(view),
                                     json=dict(frame=1, cars=[car]))
            job = '/api/jobs/' + start.json()['id']
            self.assertTrue(entered.wait(5))
            for target in (self.url, self.url + '/runs/' + linked['runs'][0]['id']):
                self.assertEqual(self.client.post(target + '/trash', json=dict(version=3)).status_code, 409)
            self.assertEqual(self.client.get('/api/activity-trash').json(), [])
            self.assertEqual(self.client.post(job + '/cancel').status_code, 200)
            for _ in range(100):
                if self.client.get(job).json()['status'] == 'cancelled':
                    break
                time.sleep(.02)
            self.assertEqual(self.client.get(job).json()['status'], 'cancelled')
        self.assertEqual((original.read_bytes(), self.publication(view)), previous)
        folder = self.home / 'studio' / view
        self.assertEqual([p.name for p in folder.glob('tracks-*.json')], [f'tracks-{previous[1][0]}.json'])

    def tracked_clips(self, starts):
        original = self.recording()
        self.setup_runs()
        for i, start in enumerate(starts):
            item = self.post(self.links[i], version=3 + i, asset_id=self.asset,
                             start_frame=start, end_frame=start + 11)
            self.track(item['runs'][i]['sources'][0]['id'], start)
        return original, [run['sources'][0]['id'] for run in item['runs']]

    def test_retracking_one_link_invalidates_only_that_editors_commands(self):
        _, (first, second) = self.tracked_clips((0, 0))
        url = '/api/videos/' + first
        other = '/api/videos/' + second
        old = self.client.get(url + '/results')
        original = {'X-RC-Tracks': old.headers['X-RC-Tracks']}
        peer = self.client.get(other + '/results')
        other_headers = {'X-RC-Tracks': peer.headers['X-RC-Tracks']}
        self.track(first, 0)
        fresh = self.client.get(url + '/results')
        current = {'X-RC-Tracks': fresh.headers['X-RC-Tracks']}
        self.assertNotEqual(current, original)
        car = dict(id=1, name='Amber', bbox=[25, 40, 20, 15])
        correction = dict(frame=5, cars=[car], keep_prefix=True, bidirectional=False)
        for stale in (original, other_headers):
            failed = self.client.post(url + '/track', json=correction, headers=stale)
            self.assertEqual(failed.status_code, 409, failed.text)
            failed = self.client.patch(url + '/cars/1', json=dict(name='Wrong'), headers=stale)
            self.assertEqual(failed.status_code, 409, failed.text)
        self.assertEqual(self.client.get(url + '/results').content, fresh.content)
        self.assertEqual(self.client.get('/api/jobs').json(), [])
        renamed = self.client.patch(other + '/cars/1', json=dict(name='Still current'), headers=other_headers)
        self.assertEqual(renamed.status_code, 200, renamed.text)
        self.assertEqual(self.client.get(url + '/results').headers['X-RC-Tracks'], current['X-RC-Tracks'])
        self.assertEqual(self.track(first, 5, keep_prefix=True)['corrected_frame'], 5)

    def test_linked_report_checks_only_its_recording_per_request(self):
        original, keys = self.tracked_clips((0, 12))
        original.with_name('Unrelated.avi').touch()
        for key, start in zip(keys, (0, 12), strict=True):
            url = '/api/videos/' + key
            for suffix in ('', '/results'):
                with self.subTest(start=start, suffix=suffix):
                    with patch.object(RecordingStore, 'asset_id', wraps=RecordingStore.asset_id) as identify:
                        response = self.client.get(url + suffix)
                    self.assertEqual(response.status_code, 200, response.text)
                    data = response.json()
                    self.assertEqual((data['video'] if suffix else data)['id'], key)
                    self.assertEqual(data['end_frame' if suffix else 'source_end'], start + 11)
                    self.assertIn(identify.call_args_list, ([], [call(original.name)]))
        self.assertEqual(self.client.get(url).status_code, 200)
        original.write_bytes(b'replacement')
        self.assertEqual(self.client.get(url + '/results').status_code, 404)

    def test_linked_report_requires_its_own_video_id(self):
        # Frame 5 is valid for both clips. Only the link can distinguish them.
        _, (first, second) = self.tracked_clips((0, 4))
        url = '/api/videos/' + first
        store = RecordingStore(self.root)
        saved, other = (store.recording('alice', key) for key in (first, second))
        path = saved.tracks_file(saved.analysis().id)
        original = path.read_bytes()
        foreign = other.tracks_file(other.analysis().id).read_bytes()
        missing = json.loads(original)
        del missing['video']['id']
        # The worker's publication path refuses samples of another link before any reader can see them.
        for invalid in (json.loads(foreign), missing):
            with self.assertRaises(HTTPException) as refused:
                publish_tracks(store, 'alice', first, invalid)
            self.assertEqual(refused.exception.status_code, 409)
            self.assertEqual(saved.tracks_version(), path.stem.removeprefix('tracks-'))
            self.assertEqual(list(path.parent.glob('tracks-*.json')), [path])
        car = dict(id=1, name='Amber', bbox=[25, 40, 20, 15])
        resume = dict(frame=5, cars=[car], keep_prefix=True, bidirectional=False)
        for reason, invalid in (('foreign', foreign), ('missing', json.dumps(missing).encode())):
            path.write_bytes(invalid)
            headers = self.track_headers(first)
            for route in ('/results', '/export/json', '/export/csv'):
                with self.subTest(reason=reason, route=route):
                    self.assertEqual(self.client.get(url + route).status_code, 409)
            self.assertEqual(self.client.post(url + '/track', headers=headers, json=resume).status_code, 409, reason)
            self.assertEqual(path.read_bytes(), invalid)
        path.write_bytes(original)
        self.assertEqual(self.client.get(url + '/results').json()['video']['id'], first)
        self.assertEqual(self.track(first, 5, keep_prefix=True)['start_frame'], 0)

    def test_split_clip_uses_independent_results_and_offline_reports(self):
        original = self.recording()
        self.setup_runs()
        body = dict(asset_id=self.asset, version=3)
        invalid = dict(body, start_frame=3, end_frame=24)
        self.assertEqual(self.client.post(self.links[0], json=invalid).status_code, 422)
        first = self.post(self.links[0], **body, end_frame=11)['runs'][0]['sources'][0]['id']
        second = self.post(self.links[1], asset_id=self.asset, version=4, start_frame=12)['runs'][1]['sources'][0]['id']
        url = '/api/videos/' + first
        self.assertEqual(self.client.get(url).json()['source_end'], 11)
        car = dict(id=1, name='Amber', bbox=[20, 40, 20, 15])
        self.assertEqual(self.client.post(url + '/track', json=dict(frame=0, end_frame=12, cars=[car])).status_code, 422)
        self.assertEqual(self.track(first, 0)['end_frame'], 11)
        report = self.links[0] + '/' + first + '/report'
        expected = self.client.get(report).raise_for_status().json()
        self.assertEqual(expected['result']['video']['id'], first)
        before = self.publication(first)
        result = self.track(second, 12)
        self.assertEqual([s['frame'] for s in result['cars'][0]['samples']], list(range(12, 24)))
        self.track(second, 13)
        self.assertEqual(self.publication(first), before)
        self.assertFalse(list((self.home / 'studio').glob(self.asset + '/tracks*')))
        original.unlink()
        self.assertEqual(self.client.get(report).raise_for_status().json(), expected)
