"""Practice lap replay must stay tied to the original, visible timing evidence."""
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np

from practice_clips import rotated_clips
from practice_journal import read_history
from test_vehicle_library import VehicleLibraryCase


EMPTY = dict(complete=False, parts=[])


class PracticeVideoTests(VehicleLibraryCase):
    def setUp(self):
        super().setUp()
        self.run, self.stint, self.car = self.add(10.5)  # One lap from 10.5 to 13.5.
        self.practice = '/api/practice/' + self.store.session
        self.metrics = f'/api/activities/{self.store.session}/runs/{self.run}/metrics'
        self.video = f'{self.practice}/runs/{self.run}/laps/{self.stint}/1/video'
        self.catalogue = self.workspace.catalogue

    def clips(self, start, count=1, *, run=None):
        run = run or self.run
        self.assertEqual(rotated_clips(self.store, run, start, count), count)
        session, _ = self.catalogue.get(self.store.session)
        return next(r for r in session.runs if r.id == run).sources[-count:]

    def path(self, link):
        return self.store.workspace.clip_path(self.catalogue.view(link.id).name)

    def manifest(self):
        response = self.client.get(self.video)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def denied(self, url, link):
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.get(url + '/' + link.id).status_code, 404)

    def test_preview_uses_the_rotated_clip_without_spending_a_photo_slot(self):
        archive = '/api/live/photo-archive'
        self.client.put(archive, json=dict(limit=0, revision=0)).raise_for_status()
        self.store.capture_photo(self.stint, b'over quota')
        self.store.flush()
        self.assertTrue(self.store.photo_limit_reached)
        self.assertNotIn('photo', self.client.get(self.url).json()['entries'][0])
        _, second = self.clips(8, 2)
        row, = self.client.get(self.url).json()['entries']
        self.assertEqual(row['photo'], 'video')
        self.assertFalse(row.get('can_learn'))
        url = f'/api/activities/{self.store.session}/vehicles/photos/{self.stint}'
        reply = self.client.get(url)
        self.assertEqual(reply.status_code, 200)
        image = cv2.imdecode(np.frombuffer(reply.content, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape[:2], (21, 26))
        self.assertAlmostEqual(image.mean(), 140, delta=8)
        self.assertEqual(self.client.get(archive).json()['count'], 0)
        self.store.clip_state(self.path(second).name, 'writing')
        self.assertEqual(self.client.get(url).status_code, 204)

    def test_preview_and_replay_reject_a_redirected_video_folder(self):
        link, = self.clips(10)
        folder = self.path(link).parent
        original = type(folder).is_symlink
        url = f'/api/activities/{self.store.session}/vehicles/photos/{self.stint}'
        with patch.object(type(folder), 'is_symlink', lambda p: p == folder or original(p)):
            self.assertEqual(self.client.get(url).status_code, 204)
            self.assertEqual(self.manifest(), EMPTY)

    def test_rotation_uses_clip_seconds_and_exclusive_end_and_supports_byte_ranges(self):
        first, second = self.clips(10, 2)
        self.assertEqual(self.manifest(), dict(complete=True, parts=[
            dict(source=first.id, start=.5, end=2, offset=0),
            dict(source=second.id, start=0, end=1.5, offset=1.5)]))
        for link in (first, second):
            original = self.path(link).read_bytes()
            url = self.video + '/' + link.id
            self.assertEqual(self.client.get(url).content, original)
            reply = self.client.get(url, headers={'Range': 'bytes=8-39'})
            self.assertEqual(reply.status_code, 206)
            self.assertEqual(reply.headers['content-type'], 'video/mp4')
            self.assertEqual(reply.headers['content-range'], f'bytes 8-39/{len(original)}')
            self.assertEqual(reply.content, original[8:40])

    def test_rejects_an_unexpected_playback_clock(self):
        link, = self.clips(10)
        with patch('src.web.services.practice_video.video_metadata',
                   return_value=dict(frames=60, fps=15, duration=4)):
            self.assertEqual(self.manifest(), EMPTY)
            self.assertEqual(self.client.get(self.video + '/' + link.id).status_code, 404)

    def test_data_only_and_non_contiguous_parts_are_not_complete(self):
        self.assertEqual(self.manifest(), EMPTY)
        late, = self.clips(12)
        early, = self.clips(9)
        outside, = self.clips(13.5)
        self.assertEqual(self.manifest(), dict(complete=False, parts=[
            dict(source=early.id, start=1.5, end=2, offset=0),
            dict(source=late.id, start=0, end=1.5, offset=1.5)]))
        self.assertEqual(self.client.get(self.video + '/' + outside.id).status_code, 404)

    def test_overlapping_recording_clocks_cannot_identify_the_same_lap(self):
        first, = self.clips(10)
        second, = self.clips(11)
        self.assertEqual(self.manifest(), EMPTY)
        for link in (first, second):
            self.assertEqual(self.client.get(self.video + '/' + link.id).status_code, 404)

    def test_a_saved_row_cannot_turn_an_imported_video_into_practice_media(self):
        original, = self.clips(10)
        path = self.store.workspace.clip_path('imported.mp4')
        path.write_bytes(self.path(original).read_bytes())
        _, version = self.catalogue.get(self.store.session)
        asset = self.workspace.store.asset_id(path.name)
        session, _ = self.workspace.attach(self.store.session, self.run, asset, None, None, version)
        imported = session.runs[0].sources[-1]
        with self.catalogue.transaction(write=True) as db:
            db.execute('UPDATE practice_clips SET name=? WHERE name=?', (path.name, self.path(original).name))
        self.assertEqual(self.manifest(), EMPTY)
        self.assertEqual(self.client.get(self.video + '/' + imported.id).status_code, 404)

    def test_requests_recheck_saved_state_and_file_identity(self):
        first, second = self.clips(10, 2)
        self.assertTrue(self.manifest()['complete'])
        self.store.clip_state(self.path(first).name, 'writing')
        self.assertEqual(self.client.get(self.video + '/' + first.id).status_code, 404)
        self.assertEqual(self.manifest(), dict(complete=False, parts=[
            dict(source=second.id, start=0, end=1.5, offset=1.5)]))
        path = self.path(second)
        path.write_bytes(path.read_bytes() + b'changed')
        self.assertEqual(self.client.get(self.video + '/' + second.id).status_code, 404)
        self.assertEqual(self.manifest(), EMPTY)
        path.unlink()
        self.assertEqual(self.manifest(), EMPTY)

    def test_another_lap_run_session_owner_or_trashed_run_cannot_supply_video(self):
        link, = self.clips(10)
        run, stint, _ = self.add(10.5)
        unrelated, = self.clips(10, run=run)
        self.assertEqual(self.client.get(self.video + '/' + unrelated.id).status_code, 404)
        self.assertEqual([part['source'] for part in self.manifest()['parts']], [link.id])
        other = self.session('b')
        for url in (self.video.replace('/1/video', '/2/video'), self.video.replace(self.stint, stint),
                    self.video.replace(self.run, run), self.video.replace(self.store.session, other.session)):
            self.denied(url, link)
        route = next(r for r in self.client.app.routes if r.path == '/api/practice/{key}/laps')
        user = route.dependant.dependencies[0].call
        with patch.dict(self.client.app.dependency_overrides, {user: lambda: 'other'}):
            self.denied(self.video, link)
        session, version = self.catalogue.get(self.store.session)
        trash, _ = self.catalogue.move_to_trash(session, version, 0)
        self.denied(self.video, link)
        self.catalogue.restore(trash)
        self.assertEqual(self.client.get(self.video + '/' + link.id).status_code, 200)

    def test_only_original_full_recording_links_are_eligible(self):
        link, = self.clips(10)
        session, version = self.catalogue.get(self.store.session)
        run, = session.runs
        for change in (dict(start_frame=1), dict(end_frame=55), dict(offset_s=1), dict(kind='telemetry')):
            with self.subTest(change=change):
                changed = replace(run, sources=(replace(link, **change),))
                version = self.catalogue.save(replace(session, runs=(changed,)), version)
                self.assertEqual(self.manifest(), EMPTY)
                self.assertEqual(self.client.get(self.video + '/' + link.id).status_code, 404)
        self.catalogue.save(session, version)
        with self.catalogue.transaction(write=True) as db:
            db.execute('UPDATE recording_views SET last=15 WHERE id=?', (link.id,))
        self.assertEqual(self.manifest(), EMPTY)
        self.assertEqual(self.client.get(self.video + '/' + link.asset_id).status_code, 404)

    def test_reassignment_changes_the_car_but_preserves_the_lap_and_journal(self):
        self.clips(10, 2)
        _, other, target = self.add(25, self.run)
        before = self.manifest()
        rows = {row['id']: row for row in read_history(self.store)}
        change = self.change(rows[self.stint], rows[other]['vehicle_id'])
        reply = self.client.patch(self.url, json=dict(changes=[change]))
        reply.raise_for_status()
        journal = self.client.get(self.url).raise_for_status().json()['entries']
        self.assertEqual([row['vehicle'] for row in reply.json()['entries']], [target, target])
        self.assertEqual([row['vehicle'] for row in journal], [target, target])
        metrics = self.client.get(self.metrics).json()
        self.assertEqual([row['vehicle'] for row in metrics['cars']], [target, target])
        vehicle, = metrics['vehicles']
        self.assertEqual((vehicle['cars'], vehicle['laps']), ([row['id'] for row in journal], 2))
        laps = [(row['id'], lap['number'], lap['duration']) for row in journal for lap in row['laps']]
        self.assertEqual([(lap['car'], lap['number'], lap['duration']) for lap in metrics['laps']], laps)
        self.assertEqual(len(laps), 2)
        self.assertEqual(self.manifest(), before)
