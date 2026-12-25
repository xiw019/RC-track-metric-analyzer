"""Photo and label provenance in the practice identity library."""
from unittest.mock import patch

import cv2
import numpy as np

from practice_journal import read_history
from src.domain.practice import Observation
from src.live.continuous import Continuous
from test_vehicle_library import VehicleLibraryCase


class PhotoSourceTests(VehicleLibraryCase):
    def capture(self, policy='photos', *, brighter_return=True, **options):
        if not self.store.run:
            self.store.begin_run('all')
        live = Continuous(self.store, policy, **options)
        live.arm([(0, 0), (220, 0), (220, 90), (0, 90)], [(170, 0), (170, 90)])
        image = np.full((90, 220, 3), 40, np.uint8)
        with patch('src.live.continuous.Discovery.detect') as detector:
            def frame(at, x=None, contrast=0):
                detector.return_value = [] if x is None else [Observation((x, 20, 22, 15), (1., 0.))]
                image[:, ::2] = 40 + contrast
                live.frame(at, image, b'')

            try:
                for i in range(11):
                    frame(i / 10, 20 + 4 * i)
                frame(1.25, 68, 50)
                frame(1.31, 70, 200)  # Sharper, but inside the sampling interval.
                frame(1.6, 74)
                frame(2.6)
                frame(3.6)
                for i in range(11):
                    frame(4 + i / 10, 76 + 4 * i)
                frame(5.25, 122, 110 if brighter_return else 10)
                self.store.flush(wait=False)
                frame(5.31, 124, 200)
                frame(5.6, 128)
            finally:
                live.disconnect('stopped')
        [row] = self.client.get(self.url).json()['entries']
        self.assertEqual([t['method'] for t in read_history(self.store)[0]['tracks']], ['new', 'resume'])
        self.assertEqual(row['track_count'], 2)
        self.assertNotIn('tracks', row)
        return row

    def edit(self, *changes):
        response = self.client.patch(self.url, json=dict(changes=changes))
        response.raise_for_status()
        return response.json()['entries']

    def assert_winner(self, row, index, at, contrast, **extra):
        url = self.url.replace('identities', 'photos/' + row['id'])
        jpeg = self.client.get(url).content
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertAlmostEqual(image.std(), contrast / 2, delta=2)
        with self.store.catalogue.transaction() as db:
            track, = db.execute('SELECT track FROM practice_photo_sources WHERE stint=?', (row['id'],)).fetchone()
        self.assertEqual(track, read_history(self.store)[0]['tracks'][index]['id'])
        expected = dict(at=at, segment=index + 1, descriptor_version='photo-v1', **extra)
        self.assertEqual(row['photo_source'], expected)
        return url

    def test_first_winner_survives_resume_until_a_raw_photo_replaces_it(self):
        row = self.capture(brighter_return=False)
        url = self.assert_winner(row, 0, 1.25, 50)
        history = read_history(self.store)
        jpeg = cv2.imencode('.jpg', np.full((20, 40, 3), 80, np.uint8))[1].tobytes()
        self.store.capture_photo(row['id'], jpeg)
        self.store.flush()
        self.assertEqual(self.client.get(url).content, jpeg)
        self.assertNotIn('photo_source', self.client.get(self.url).json()['entries'][0])
        self.assertEqual(read_history(self.store), history)

    def test_queued_winner_uses_the_resumed_track_until_deleted(self):
        camera = '01ab' * 16
        row = self.capture(camera=camera)
        url = self.assert_winner(row, 1, 5.25, 110, camera=camera)
        car = row['vehicle_id']
        [confirmed] = self.edit(self.change(row, car))
        self.assertEqual(confirmed['training_descriptor'], 'photo-v1')
        self.save_identity(self.url, vehicle=car, name='Lime', new_shell=True, previous_shell_revision=1)
        [retired] = self.client.get(self.url).json()['entries']
        self.assertTrue(retired['previous_shell'])
        self.assertEqual(retired['photo_source'], row['photo_source'])
        self.assertNotIn('training_descriptor', retired)
        self.assertNotIn('label_source', retired)
        deleted = self.client.delete(url, params=dict(revision=1, shell_revision=2))
        deleted.raise_for_status()
        self.assertNotIn('photo_source', deleted.json()['entries'][0])
        with self.store.catalogue.transaction() as db:
            self.assertIsNone(db.execute('SELECT 1 FROM practice_photo_sources WHERE stint=?', (row['id'],)).fetchone())

    def test_stream_source_stays_local_even_when_the_car_is_shared(self):
        row = self.capture(camera='stream')
        self.assert_winner(row, 1, 5.25, 110, camera='stream')
        car = row['vehicle_id']
        self.save_identity(self.url, vehicle=car, name='Lime')
        self.edit(self.change(row, car))
        other = self.session('b')
        self.photo_stint(0, (40, 210, 80), store=other)
        url = self.url.replace(self.store.session, other.session)
        data = self.client.get(url).json()
        self.assertEqual(next(c['examples'] for c in data['identities'] if c['id'] == car), 1)
        self.assertNotIn('photo_source', data['entries'][0])
        self.assertNotIn(read_history(self.store)[0]['tracks'][1]['id'], str(data))

    def test_a_track_from_another_stint_cannot_supply_photo_provenance(self):
        row = self.capture(camera="stream")
        self.add(12)
        other = read_history(self.store)[-1]
        self.assertNotEqual(row["id"], other["id"])
        with self.store.catalogue.transaction(write=True) as db:
            db.execute("UPDATE practice_photo_sources SET track=? WHERE stint=?",
                       (other["tracks"][0]["id"], row["id"]))
        current = self.client.get(self.url).raise_for_status().json()["entries"][0]
        self.assertEqual(current["photo"], "saved")
        self.assertNotIn("photo_source", current)

    def test_data_only_never_records_photo_provenance(self):
        row = self.capture('data')
        self.assertNotIn('photo', row)
        self.assertNotIn('photo_source', row)
        self.assertNotIn('training_descriptor', row)

    def test_unrelated_audit_rank_never_implies_a_verified_label_source(self):
        self.photo_stint(0, (40, 210, 80))
        self.photo_stint(5, (100, 120, 80))
        row, other = read_history(self.store)
        self.edit(dict(self.change(other, other['vehicle_id']), learn=False))
        with self.store.catalogue.transaction(write=True) as db:
            db.execute('INSERT INTO practice_feedback(rowid,stint) SELECT rowid,? FROM assignments',
                       (row['id'],))
        unknown = self.client.get(self.url).json()['entries'][0]
        self.assertTrue(unknown['confirmed'])
        self.assertNotIn('label_source', unknown)
        confirmed = self.edit(self.change(unknown, row['vehicle_id']))[0]
        self.assertEqual(confirmed['label_source'], 'confirmation')
        undone = self.edit(dict(self.change(confirmed, row['vehicle_id']), undo=True))[0]
        self.assertTrue(undone['confirmed'])
        self.assertNotIn('label_source', undone)

    def test_labels_follow_the_restored_audit_rank_not_the_last_action(self):
        for i in range(3):
            self.photo_stint(i * 5, (40, 210, 80))
        a, b, broken = read_history(self.store)
        self.store.capture_photo(broken['id'], b'bad jpeg')
        self.store.flush()
        car = a['vehicle_id']
        rows = self.edit(self.change(a, car), self.change(b, car), self.change(broken, broken['vehicle_id']))
        self.assertFalse(any('photo_source' in r for r in rows))
        self.assertEqual([r['label_source'] for r in rows], ['confirmation', 'assignment', 'confirmation'])
        self.assertEqual([r.get('training_descriptor') for r in rows], ['photo-v1', 'photo-v1', None])
        confirmed = self.edit(self.change(rows[1], car))[1]
        self.assertEqual(confirmed['label_source'], 'confirmation')
        restored = self.edit(dict(self.change(confirmed, car), undo=True))[1]
        self.assertEqual(restored['label_source'], 'assignment')
        with self.store.catalogue.transaction(write=True) as db:
            db.execute('UPDATE practice_feedback SET rowid=1000 WHERE stint=?', (b['id'],))
        [_, unknown, _] = self.client.get(self.url).json()['entries']
        self.assertTrue(unknown['confirmed'])
        self.assertNotIn('label_source', unknown)
