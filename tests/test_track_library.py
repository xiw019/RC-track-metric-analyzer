"""Exercise published track revisions without a camera, renderer or tracking job."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.web.routes.track_library import register_track_library
from src.web.services.activity_catalogue import CatalogueUnavailable
from src.web.services.recording_store import RecordingStore
from run_fixture import save_setup, stub_link
from src.web.services.track_library import TrackLibrary


LIBRARY = '/api/track-library'
OUTER = [[0, 0], [6.5, 0], [6.5, 5], [0, 5]]
HOLE = [[1, 1], [3, 1], [3, 2], [1, 2]]


class TrackLibraryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = RecordingStore(Path(temp.name))
        self.library = TrackLibrary(self.store)
        self.client = self.open_library('alice')
        track = self.post(LIBRARY, {'name': ' A Track '})
        self.layouts = f"{LIBRARY}/{track['id']}/layouts"
        layout = self.post(self.layouts, {'name': 'Circuit'})['layouts'][0]
        self.revisions = f"{self.layouts}/{layout['id']}/revisions"

    def open_library(self, owner):
        app = FastAPI()
        register_track_library(app, lambda: owner, self.store)
        return self.enterContext(TestClient(app))

    def post(self, url, data):
        response = self.client.post(url, json=data)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def test_gridless_map_and_rcp_layout_reopen_with_original_geometry(self):
        track = self.post(self.revisions, dict(outer=OUTER, holes=[HOLE]))
        first = track['layouts'][0]['revisions'][0]
        self.assertIsNone(first['tile_size_m'])
        self.assertEqual(first['holes'], [HOLE])
        updated = self.post(self.revisions, dict(outer=OUTER))
        self.assertEqual(updated['layouts'][0]['revisions'][0], first)
        other = self.post(self.layouts, {'name': 'Mini Z'})['layouts'][1]
        track = self.post(f"{self.layouts}/{other['id']}/revisions", dict(outer=OUTER, tile_size_m=.3))
        self.assertEqual(track['name'], 'A Track')
        rcp, = track['layouts'][1]['revisions']
        self.assertEqual((rcp['number'], rcp['outer'], rcp['tile_size_m']), (1, OUTER, .3))
        self.assertEqual(self.open_library('alice').get(LIBRARY).json(), [track])
        revision = self.library.revision('alice', first['id'])
        self.assertEqual(revision.holes[0][0], (1, 1))
        with self.assertRaises(TypeError):
            revision.holes[0][0] = (0, 0)

    def test_publication_keeps_source_snapshot_without_access_to_original_video(self):
        source = self.store.videos_dir('alice') / 'practice.mp4'
        source.touch()
        key = stub_link(self.store, 'alice')
        data = dict(points=OUTER, width=6.5, height=5)
        save_setup(self.store, 'alice', key, calibration=dict(data))
        self.assertEqual(self.client.post(self.revisions, json=dict(video_id=key)).status_code, 422)
        data['drive_mask'] = dict(outer=OUTER, holes=[HOLE])
        before = save_setup(self.store, 'alice', key, calibration=dict(data))
        track = self.post(self.revisions, dict(video_id=key))
        self.assertEqual(before, self.store.recording('alice', key).setup())
        first, = track['layouts'][0]['revisions']
        self.assertEqual((first['video_id'], first['outer'], first['holes']), (key, OUTER, [HOLE]))
        self.assertEqual(len(first['calibration_digest']), 64)
        self.assertEqual(first['source_stamp'], [0, source.stat().st_mtime_ns])
        data['drive_mask'] = None
        save_setup(self.store, 'alice', key, calibration=dict(data))
        source.unlink()
        self.assertEqual(self.client.get(LIBRARY).json(), [track])

    def test_review_is_read_only_and_rejects_changed_inputs(self):
        source = self.store.videos_dir('alice') / 'practice.mp4'
        source.touch()
        key = stub_link(self.store, 'alice')
        data = dict(points=OUTER, width=6.5, height=5, drive_mask=dict(outer=OUTER))
        save_setup(self.store, 'alice', key, calibration=dict(data))
        url = f'{LIBRARY}/sources/{key}'
        self.assertEqual(self.open_library('bob').get(url).status_code, 404)
        draft = self.client.get(url).json()
        self.assertEqual(self.client.get(LIBRARY).json()[0]['layouts'][0]['revisions'], [])
        draft['holes'] = [HOLE]
        first, = self.post(self.revisions, draft)['layouts'][0]['revisions']
        self.assertEqual(first['source_key'], draft['source_key'])
        self.assertEqual(first['holes'], [HOLE])
        self.assertFalse(self.store.recording('alice', key).setup().calibration.drive_mask.holes)
        for change in (lambda: save_setup(self.store, 'alice', key, calibration=dict(data, width=7)),
                       lambda: save_setup(self.store, 'alice', key, lens={})):
            draft = self.client.get(url).json()
            change()
            self.assertEqual(self.client.post(self.revisions, json=draft).status_code, 409)
        draft = self.client.get(url).raise_for_status().json()
        source.write_bytes(b'new')
        self.assertEqual(self.client.post(self.revisions, json=draft).status_code, 404)
        self.assertEqual(self.client.get(LIBRARY).json()[0]['layouts'][0]['revisions'], [first])

    def test_corrections_require_matching_layout_and_disjoint_islands(self):
        first, = self.post(self.revisions, dict(outer=OUTER))['layouts'][0]['revisions']
        other = self.post(self.layouts, {'name': 'Other'})['layouts'][1]
        draft = dict(outer=OUTER, base_revision_id=first['id'])
        wrong = f"{self.layouts}/{other['id']}/revisions"
        self.assertEqual(self.client.post(wrong, json=draft).status_code, 404)
        for island in (HOLE, [[1.2, 1.2], [2, 1.2], [2, 1.8]], [[3, 1], [4, 1], [4, 3]]):
            response = self.client.post(self.revisions, json=dict(draft, holes=[HOLE, island]))
            self.assertEqual(response.status_code, 422)
        history = self.post(self.revisions, draft)['layouts'][0]['revisions']
        self.assertEqual(history[0], first)
        self.assertEqual(history[1]['base_revision_id'], first['id'])

    def test_owner_and_layout_scope(self):
        track = self.post(self.revisions, dict(outer=OUTER))
        rid = track['layouts'][0]['revisions'][0]['id']
        bob = self.open_library('bob')
        self.assertEqual(bob.get(LIBRARY).json(), [])
        self.assertIsNone(self.library.revision('bob', rid))
        self.assertEqual(bob.post(self.layouts, json={'name': 'Other'}).status_code, 404)
        self.assertEqual(bob.post(self.revisions, json=dict(outer=OUTER)).status_code, 404)
        other = self.post(LIBRARY, {'name': 'A Track'})
        wrong = self.revisions.replace(track['id'], other['id'])
        self.assertEqual(self.client.post(wrong, json=dict(outer=OUTER)).status_code, 404)

    def test_damaged_calibration_keeps_previous_map_and_rejects_foreign_sources(self):
        track = self.post(self.revisions, dict(outer=OUTER))
        source = self.store.videos_dir('alice') / 'practice.mp4'
        source.touch()
        key = stub_link(self.store, 'alice')
        save_setup(self.store, 'alice', key, calibration=dict(points=OUTER, width=6.5, height=5,
                                                              drive_mask=dict(outer=OUTER)))
        with self.store.recording('alice', key).catalogue.transaction(write=True) as db:
            db.execute("UPDATE setup SET calibration='{' WHERE source=?", (key,))
        self.assertEqual(self.client.post(self.revisions, json=dict(video_id=key)).status_code, 422)
        (self.store.videos_dir('bob') / 'other.mp4').touch()
        other = stub_link(self.store, 'bob')
        self.assertEqual(self.client.post(self.revisions, json=dict(video_id=other)).status_code, 404)
        self.assertEqual(self.client.get(LIBRARY).json(), [track])

    def test_invalid_input_never_publishes(self):
        for body in [{}, dict(outer=OUTER, tile_size_m=0), dict(outer=OUTER, video_id='a'*24),
                     dict(outer=HOLE, holes=[OUTER]), dict(outer=[[0, 0], [1, 1], [0, 1], [1, 0]])]:
            with self.subTest(body=body):
                self.assertEqual(self.client.post(self.revisions, json=body).status_code, 422)
        self.assertEqual(self.client.get(LIBRARY).json()[0]['layouts'][0]['revisions'], [])

    def test_failed_publication_rolls_back_and_concurrent_writers_get_distinct_numbers(self):
        with patch.object(TrackLibrary, '_tracks', side_effect=sqlite3.OperationalError('full')), \
                self.assertRaises(CatalogueUnavailable):
            self.client.post(self.revisions, json=dict(outer=OUTER))
        with ThreadPoolExecutor(2) as pool:
            writes = [pool.submit(self.post, self.revisions, dict(outer=OUTER)) for _ in range(2)]
            for write in writes:
                write.result(timeout=10)
        history = self.client.get(LIBRARY).json()[0]['layouts'][0]['revisions']
        self.assertEqual([r['number'] for r in history], [1, 2])
        self.assertNotEqual(history[0]['id'], history[1]['id'])
