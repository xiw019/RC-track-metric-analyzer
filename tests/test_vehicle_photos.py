"""A deleted practice crop must not return through footage or label undo."""
from unittest.mock import patch

from practice_journal import read_history
from src.web.services.reid_feedback import MAX_VIEWS
from test_vehicle_library import VehicleLibraryCase
import timed_run


GREEN = (40, 210, 80)


class VehiclePhotoTests(VehicleLibraryCase):
    def photo(self, stint):
        return self.url.replace('identities', 'photos/' + stint)

    def edit(self, *changes):
        response = self.client.patch(self.url, json=dict(changes=changes))
        response.raise_for_status()
        return response.json()

    def remove(self, row, shell=1):
        params = {'revision': row['revision'], 'shell_revision': shell}
        response = self.client.delete(self.photo(row['id']), params=params)
        response.raise_for_status()
        data = response.json()
        self.assertEqual(data, self.client.get(self.url).json())
        return data

    def test_delete_preserves_timing_and_neither_footage_nor_undo_restores_the_photo(self):
        run = self.photo_stint(0, GREEN)
        self.photo_stint(5, GREEN, run)
        a, b = read_history(self.store)
        self.edit(self.change(a, a['vehicle_id']), self.change(b, b['vehicle_id']))
        moved = self.edit(self.change(read_history(self.store)[1], a['vehicle_id']))
        self.assert_pairs(moved, 1, 0)
        clip = self.store.reserve(run, 0)
        clip.parent.mkdir(parents=True, exist_ok=True)
        clip.write_bytes(b'original footage')
        self.store.clip_state(clip.name, 'saved')
        before = read_history(self.store)
        photo = self.photo(b['id'])
        self.assertEqual(self.client.delete(photo, params={'revision': 1, 'shell_revision': 1}).status_code, 409)
        self.assertEqual(self.client.get(photo).status_code, 200)
        deleted = self.remove(before[1])
        self.assertEqual(read_history(self.store), before)
        self.assert_pairs(deleted, 0, 0)
        self.assertEqual(deleted['identities'][0]['examples'], 1)
        self.assertEqual(self.client.delete(photo, params={'revision': 2, 'shell_revision': 1}).status_code, 404)

        undo = dict(self.change(before[1], b['vehicle_id']), undo=True)
        restored = self.edit(undo)['entries'][1]
        self.assertEqual(restored['vehicle_id'], b['vehicle_id'])
        for row in (deleted['entries'][1], restored):
            self.assertEqual(row['photo'], 'deleted')
            flags = ('can_learn', 'confirmed', 'in_training', 'suggestion')
            self.assertFalse(any(row.get(k) for k in flags))
        with self.store.catalogue.transaction() as db:
            for table in ('practice_photos', 'practice_feedback'):
                self.assertEqual([r[0] for r in db.execute(f'SELECT stint FROM {table}')], [a['id']])
        with patch('src.web.services.vehicle_library.cv2.VideoCapture') as capture:
            self.assertEqual(self.client.get(photo).status_code, 204)
            capture.assert_not_called()
        self.assertEqual(clip.read_bytes(), b'original footage')

    def test_failed_label_removal_preserves_the_saved_photo_and_feedback(self):
        self.photo_stint(0, GREEN)
        [row] = read_history(self.store)
        before = self.edit(self.change(row, row['vehicle_id']))
        photo = self.photo(row['id'])
        jpeg = self.client.get(photo).content
        with self.store.catalogue.transaction(write=True) as db:
            db.execute("""CREATE TRIGGER stop_removal BEFORE DELETE ON practice_feedback
                          BEGIN SELECT RAISE(ABORT, 'test interruption'); END""")
        self.assertEqual(self.client.delete(photo + '?revision=1&shell_revision=1').status_code, 503)
        self.assertEqual(self.client.get(photo).content, jpeg)
        self.assertEqual(self.client.get(self.url).json(), before)

    def test_revision_visibility_and_capture_guards_do_not_delete(self):
        run = self.photo_stint(0, GREEN)
        key = read_history(self.store)[0]['id']
        photo = self.photo(key)
        jpeg = self.client.get(photo).content
        self.assertEqual(self.client.delete(photo).status_code, 422)
        self.assertEqual(self.client.delete(photo, params={'revision': -1, 'shell_revision': 1}).status_code, 422)
        url = photo + '?revision=0&shell_revision=1'
        with patch.object(self.client.app.state.live, 'session', object()):
            self.assertEqual(self.client.delete(url).status_code, 409)
        routes = self.client.app.routes
        library = next(r for r in routes if getattr(r, 'name', '') == 'identities' and 'GET' in r.methods)
        user = library.dependant.dependencies[0].call
        with patch.dict(self.client.app.dependency_overrides, {user: lambda: 'other'}):
            self.assertEqual(self.client.delete(url).status_code, 404)
        other = self.session('b')
        self.assertEqual(self.client.delete(url.replace(self.store.session, other.session)).status_code, 404)
        _, missing, _ = self.add(5, run)
        self.assertEqual(self.client.delete(self.photo(missing) + '?revision=0&shell_revision=1').status_code, 404)
        _, active, _ = timed_run.admit(self.store, None, 10)
        self.store.capture_photo(active, jpeg)
        self.store.flush()
        self.assertEqual(self.client.delete(self.photo(active) + '?revision=0&shell_revision=1').status_code, 409)
        catalogue = self.workspace.catalogue
        trash, _ = catalogue.move_to_trash(*catalogue.get(self.store.session), 0)
        self.assertEqual(self.client.delete(url).status_code, 404)
        catalogue.restore(trash)
        self.assertEqual(self.client.get(photo).content, jpeg)

    def test_training_flags_exclude_overflow_and_broken_images_and_refill_on_delete(self):
        run = None
        for i in range(MAX_VIEWS + 1):
            run = self.photo_stint(i * 5, GREEN, run)
        rows = read_history(self.store)
        self.store.capture_photo(rows[-1]['id'], b'bad jpeg')
        self.store.flush()
        result = self.edit(*(self.change(row, rows[0]['vehicle_id']) for row in rows))
        entries = result['entries']
        self.assertTrue(all(r['photo'] == 'saved' and r['confirmed'] for r in entries))
        self.assertEqual([r['id'] for r in entries if r.get('in_training')], [r['id'] for r in rows[1:-1]])
        after = self.remove(entries[-1])
        self.assertTrue(all(r['in_training'] for r in after['entries'][:-1]))
        self.assertEqual(after['identities'][0]['examples'], MAX_VIEWS)

    def test_legacy_read_is_non_mutating_and_previous_shell_photos_remain_deletable(self):
        self.photo_stint(0, GREEN)
        before = self.store.catalogue.path.read_bytes()
        [row] = self.client.get(self.url).json()['entries']
        self.assertEqual(self.store.catalogue.path.read_bytes(), before)
        self.assertEqual(row['photo'], 'saved')
        self.assertFalse(row.get('in_training'))
        self.save_identity(self.url, vehicle=row['vehicle_id'], name='Lime',
                           new_shell=True, previous_shell_revision=1)
        [retired] = self.client.get(self.url).json()['entries']
        self.assertTrue(retired['previous_shell'] and retired['photo'] == 'saved')
        self.assertFalse(retired.get('can_learn'))
        url = self.photo(row['id'])
        self.assertEqual(self.client.delete(url + '?revision=0').status_code, 422)
        self.assertEqual(self.client.delete(url + '?revision=0&shell_revision=1').status_code, 409)
        self.assertEqual(self.client.get(url).status_code, 200)
        [removed] = self.remove(retired, shell=2)['entries']
        self.assertTrue(removed['previous_shell'] and removed['photo'] == 'deleted')
