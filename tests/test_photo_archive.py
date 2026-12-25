"""The owner photo limit must never discard timing or evict another crop."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

import cv2
import numpy as np

from practice_journal import read_history
from src.web.services.activity_catalogue import CatalogueUnavailable
from test_vehicle_library import VehicleLibraryCase
import timed_run


ARCHIVE = '/api/live/photo-archive'
JPEG = cv2.imencode('.jpg', np.full((20, 32, 3), 80, np.uint8))[1].tobytes()


class PhotoArchiveTests(VehicleLibraryCase):
    def assert_archive(self, count=0, limit=None, revision=0):
        response = self.client.get(ARCHIVE)
        response.raise_for_status()
        self.assertEqual(response.json(), dict(count=count, limit=limit, revision=revision))

    def configure(self, limit, revision=0):
        response = self.client.put(ARCHIVE, json=dict(limit=limit, revision=revision))
        response.raise_for_status()

    def test_limits_are_strict_versioned_and_locked_during_capture(self):
        before = self.store.catalogue.path.read_bytes()
        self.assert_archive()
        self.assertEqual(self.store.catalogue.path.read_bytes(), before)
        for body in ({}, {'limit': 1}, {'revision': 0}, dict(limit=0, revision=0, purge=True),
                     *(dict(limit=x, revision=0) for x in (-1, 1_000_001, False, 1.5, '2')),
                     *(dict(limit=None, revision=x) for x in (-1, True, '0'))):
            with self.subTest(body=body):
                self.assertEqual(self.client.put(ARCHIVE, json=body).status_code, 422)
        self.configure(1_000_000)
        self.assertEqual(self.client.put(ARCHIVE, json=dict(limit=0, revision=0)).status_code, 409)
        with patch.object(self.client.app.state.live, 'session', object()):
            self.assertEqual(self.client.put(ARCHIVE, json=dict(limit=0, revision=1)).status_code, 409)
        self.assert_archive(0, 1_000_000, 1)

    def test_limit_and_count_belong_to_the_current_owner(self):
        self.photo_stint(0, (40, 210, 80))
        self.configure(2)
        routes = self.client.app.routes
        library = next(r for r in routes if getattr(r, 'name', '') == 'read_vehicles' and 'GET' in r.methods)
        user = library.dependant.dependencies[0].call
        with patch.dict(self.client.app.dependency_overrides, {user: lambda: 'other'}):
            self.assert_archive()
            self.configure(0)
            self.assert_archive(0, 0, 1)
        self.assert_archive(1, 2, 1)

    def test_batch_order_replacement_and_return_to_unlimited(self):
        run, a, _ = self.add(0)
        _, b, _ = self.add(5, run)
        _, c, _ = self.add(10, run)
        before = read_history(self.store)
        self.configure(2)
        self.store.capture_photo(b, JPEG)
        self.store.capture_photo(c, JPEG, 10, 'stream')
        self.store.capture_photo(a, JPEG, 0, 'stream')
        self.store.flush()
        self.assert_archive(2, 2, 1)
        rows = self.client.get(self.url).json()['entries']
        self.assertEqual([r['id'] for r in rows if r.get('photo') == 'saved'], [b, c])
        self.assertEqual([r['id'] for r in rows if r.get('photo_source')], [c])
        self.configure(0, 1)
        self.store.capture_photo(a, JPEG)
        self.store.capture_photo(c, JPEG, 13, 'stream')
        self.store.flush()
        self.assert_archive(2, 0, 2)
        with self.store.catalogue.transaction() as db:
            sources = db.execute('SELECT stint, at FROM practice_photo_sources').fetchall()
        self.assertEqual([tuple(row) for row in sources], [(c, 13)])
        self.configure(None, 2)
        self.store.capture_photo(a, JPEG)
        self.store.flush()
        self.assert_archive(3, None, 3)
        self.assertEqual(read_history(self.store), before)

    def test_trash_counts_across_sessions_until_explicit_deletion(self):
        other = self.session('b')
        self.photo_stint(0, (40, 210, 80), store=other)
        [old] = read_history(other)
        catalogue = self.workspace.catalogue
        trash, _ = catalogue.move_to_trash(*catalogue.get(other.session), 0)
        self.assert_archive(1)
        self.configure(1)
        self.photo_stint(0, (40, 40, 220))
        self.assertFalse(self.client.get(self.url).json()['entries'][0].get('photo'))
        catalogue.restore(trash)
        url = f"/api/activities/{other.session}/vehicles/photos/{old['id']}"
        self.client.delete(url, params=dict(revision=0, shell_revision=1)).raise_for_status()
        self.assert_archive(0, 1, 1)
        self.photo_stint(5, (40, 40, 220))
        self.assert_archive(1, 1, 1)
        self.assertEqual(self.client.get(self.url).json()['entries'][-1]['photo'], 'saved')

    def test_only_committed_skips_raise_the_capture_notice(self):
        self.configure(1)
        run, key, _ = self.add(0)
        self.store.capture_photo(key, JPEG)
        self.store.flush()
        self.assertFalse(self.store.photo_limit_reached)
        _, skipped, _ = self.add(5, run)
        self.store.capture_photo(skipped, JPEG, 6, 'stream')
        # A duplicate lap fails after the writer decided to skip the image.
        with self.assertRaises(CatalogueUnavailable):
            self.store.flush(lap=(skipped, 1, 8, 3))
        self.assertFalse(self.store.photo_limit_reached)
        self.store.flush()
        self.assertTrue(self.store.photo_limit_reached)
        self.assert_archive(1, 1, 1)

    def test_two_queued_writers_share_one_slot_and_keep_both_laps(self):
        self.configure(1)
        stores = [self.store, self.session('b')]
        ready = Barrier(2)

        def write(store):
            run, key, _ = timed_run.admit(store, None, 0)
            store.start_stream()
            try:
                store.sample(key, 3, (10, 10, 30, 20))
                store.capture_photo(key, JPEG, 3, 'stream')
                ready.wait(timeout=5)
                store.flush(wait=False)
                timed_run.finish(store, run, 'absent', lap=(key, 1, 3, 3), leaving=[key])
            finally:
                store.stop_stream()
            return read_history(store)[0]

        with ThreadPoolExecutor(2) as pool:
            rows = list(pool.map(write, stores))
        self.assertTrue(all(r['seen'] == 3 and len(r['laps']) == 1 and r['reason'] == 'absent' for r in rows))
        self.assert_archive(1, 1, 1)
        self.assertEqual(sum(s.photo_limit_reached for s in stores), 1)
        with self.store.catalogue.transaction() as db:
            photos = list(db.execute('SELECT stint FROM practice_photos'))
            self.assertEqual(len(photos), 1)
            self.assertEqual(list(db.execute('SELECT stint FROM practice_photo_sources')), photos)
