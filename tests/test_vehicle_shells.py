"""Shell changes retire visual evidence without rewriting timing history."""
from test_vehicle_library import VehicleLibraryCase


GREEN = (40, 210, 80)
RED = (40, 40, 220)


class VehicleShellTests(VehicleLibraryCase):
    def edit(self, url, *changes):
        response = self.client.patch(url, json=dict(changes=changes))
        response.raise_for_status()
        return response.json()

    def replace_shell(self, car, revision=1):
        self.save_identity(self.url, vehicle=car, previous='Lime', name='Lime',
                           new_shell=True, previous_shell_revision=revision)
        return self.client.get(self.url).json()

    def assert_retired(self, row):
        self.assertIs(row['previous_shell'], True)
        self.assertFalse({'can_learn', 'confirmed', 'suggestion'} & row.keys())

    def test_legacy_read_and_name_or_scope_edits_preserve_revision(self):
        self.add(0)
        car = self.store.history()[0]['vehicle_id']
        with self.store.catalogue.transaction(write=True) as db:
            db.execute('CREATE TABLE vehicle_names (vehicle_id TEXT PRIMARY KEY, name TEXT NOT NULL)')
            db.execute("INSERT INTO vehicle_names VALUES(?, 'Green')", (car,))
        before = self.store.catalogue.path.read_bytes()
        [legacy] = self.client.get(self.url).json()['identities']
        self.assertEqual(self.store.catalogue.path.read_bytes(), before)
        self.assertIs(type(legacy['shell_revision']), int)
        self.assertEqual(legacy['shell_revision'], 1)
        [renamed] = self.save_identity(self.url, vehicle=car, previous='Green', name='Lime')
        self.assertEqual(renamed['shell_revision'], 1)
        [private] = self.save_identity(self.url, vehicle=car, previous='Lime', name='Lime',
                                      previous_cross_session=True, cross_session=False,
                                      previous_shell_revision=1, new_shell=False)
        self.assertEqual(private['shell_revision'], 1)
        [changed] = self.replace_shell(car)['identities']
        self.assertEqual(changed['shell_revision'], 2)
        self.assertIs(changed['cross_session'], False)
        [renamed] = self.save_identity(self.url, vehicle=car, previous='Lime', name='Fern')
        self.assertEqual(renamed['shell_revision'], 2)

    def test_shell_conflicts_are_atomic_and_types_are_strict(self):
        self.add(0)
        car = self.store.history()[0]['vehicle_id']
        self.save_identity(self.url, vehicle=car, name='Lime')
        before = self.client.get(self.url).json()
        request = dict(vehicle=car, previous='Lime', name='Fern', new_shell=True)
        for extra, status in [
            ({}, 409), (dict(previous_shell_revision=2), 409),
            (dict(previous_shell_revision=1, previous='Old'), 409),
            (dict(previous_shell_revision=1, vehicle=None, previous=''), 409),
            (dict(previous_shell_revision=1, new_shell=1), 422),
            (dict(previous_shell_revision=True), 422), (dict(previous_shell_revision=0), 422),
            (dict(previous_shell_revision='1'), 422),
        ]:
            with self.subTest(extra=extra):
                self.assertEqual(self.client.post(self.url, json={**request, **extra}).status_code, status)
                self.assertEqual(self.client.get(self.url).json(), before)
        changed = self.replace_shell(car)
        for extra in ({}, dict(new_shell=True)):
            stale = dict(vehicle=car, previous='Lime', name='Fern', previous_shell_revision=1, **extra)
            self.assertEqual(self.client.post(self.url, json=stale).status_code, 409)
            self.assertEqual(self.client.get(self.url).json(), changed)

    def test_capture_order_separates_training_recall_and_suggestions_across_shells(self):
        old, rival, fresh = [[.6, .4], 15], [[.4, .6], 16], [[.7, .3], 17]
        run = self.photo_stint(20, GREEN, profile=old)
        [first] = self.store.history()
        car, number = first['vehicle_id'], first['vehicle']
        self.save_identity(self.url, vehicle=car, name='Lime')
        self.photo_stint(25, GREEN, run, vehicle=number)
        self.photo_stint(20, RED, run, profile=rival)
        self.photo_stint(30, GREEN, run)
        rows = self.store.history()
        before = self.edit(self.url, *(self.change(r, r['vehicle_id']) for r in rows[:3]))
        self.assert_pairs(before, 1, 1)
        self.assertEqual(before['entries'][3]['suggestion'], car)
        photo = self.url.replace('identities', 'photos/' + first['id'])
        jpeg = self.client.get(photo).content
        self.assertTrue(jpeg)
        self.assertIn((number, old), self.store.profiles())

        retired = self.replace_shell(car)
        for row in retired['entries'][:2]:
            self.assert_retired(row)
        self.assertTrue(retired['entries'][2]['confirmed'])
        self.assertEqual({c['id']: c['examples'] for c in retired['identities'] if c['examples']},
                         {rows[2]['vehicle_id']: 1})
        self.assert_pairs(retired, 0, 0)
        self.assertEqual(self.client.get(photo).content, jpeg)
        self.assertEqual(self.store.profiles(), [(rows[2]['vehicle'], rival)])

        # A new Run starts at zero. Matching paint alone cannot date an old photo.
        run = self.photo_stint(0, GREEN, vehicle=number, profile=fresh)
        self.photo_stint(5, GREEN, run, vehicle=number)
        self.photo_stint(10, GREEN, run)
        new = self.store.history()[4:6]
        current = self.edit(self.url, *(self.change(r, car) for r in new))
        self.assert_pairs(current, 1, 0)
        self.assertEqual(next(c['examples'] for c in current['identities'] if c['id'] == car), 2)
        self.assertNotIn('suggestion', current['entries'][3])
        self.assertEqual(current['entries'][-1]['suggestion'], car)
        self.assertIn((number, fresh), self.store.profiles())
        third = self.replace_shell(car, 2)
        self.assertEqual(next(c['shell_revision'] for c in third['identities'] if c['id'] == car), 3)
        for i in (0, 1, 4, 5):
            self.assert_retired(third['entries'][i])
        self.assertEqual(self.store.profiles(), [(rows[2]['vehicle'], rival)])
        self.assertEqual([r['laps'] for r in third['entries'][:4]], [r['laps'] for r in rows])

    def test_hidden_session_and_manual_corrections_cannot_revive_old_photos(self):
        self.photo_stint(0, GREEN, review=True)
        [first] = self.store.history()
        car = first['vehicle_id']
        self.save_identity(self.url, vehicle=car, name='Lime')
        other = self.session('b')
        url = self.url.replace(self.store.session, other.session)
        run = self.photo_stint(0, GREEN, store=other)
        self.photo_stint(5, RED, run, other)
        a, b = other.history()
        self.edit(url, self.change(a, car))
        catalogue = self.workspace.catalogue
        trash, _ = catalogue.move_to_trash(*catalogue.get(other.session), 0)
        [retired] = self.replace_shell(car)['entries']
        self.assert_retired(retired)
        self.assertTrue(retired['review'])
        catalogue.restore(trash)
        restored = self.client.get(url).json()['entries'][0]
        self.assert_retired(restored)
        moved = self.edit(url, self.change(restored, b['vehicle_id']))['entries'][0]
        self.assertEqual(moved['vehicle_id'], b['vehicle_id'])
        undo = dict(self.change(moved, car), undo=True)
        back = self.edit(url, undo)['entries'][0]
        self.assert_retired(back)
        result = self.edit(url, self.change(back, car), self.change(b, car))
        for row in result['entries']:
            self.assertEqual(row['vehicle_id'], car)
            self.assert_retired(row)
        self.assertEqual([r['laps'] for r in result['entries']], [a['laps'], b['laps']])
        self.assertEqual(self.client.get(self.url).json()['identities'][0]['examples'], 0)
        self.photo_stint(0, GREEN, store=other, vehicle=back['vehicle'])
        latest = other.history()[-1]
        current = self.edit(url, self.change(latest, car))
        self.assertTrue(current['entries'][-1]['confirmed'])
        self.assertEqual(self.client.get(self.url).json()['identities'][0]['examples'], 1)
