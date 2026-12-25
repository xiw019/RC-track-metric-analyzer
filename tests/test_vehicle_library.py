"""Desktop identity library, transactions and capture policy."""
from datetime import date
from math import comb
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import numpy as np

from practice_journal import read_history
from src.domain.activity import ActivitySession
from src.live.continuous import Continuous
from src.web.api import create_api
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.recording_store import RecordingStore
import timed_run


class VehicleLibraryCase(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        with patch.dict('os.environ', {'RC_STUDIO_DATA': root}):
            app = create_api(serve_frontend=False)
        self.client = self.enterContext(TestClient(app, base_url='http://127.0.0.1',
                                                   client=('127.0.0.1', 5000)))
        self.workspace = ActivityWorkspace(RecordingStore(Path(root)), 'local')
        self.store = self.session('a')
        self.url = '/api/practice/' + self.store.session + '/identities'

    def session(self, letter):
        key = letter * 24
        self.workspace.catalogue.save(ActivitySession(key, 'Practice', date.today()))
        store = PracticeStore(self.workspace, key)
        store.prepare()
        return store

    def add(self, start, run=None, store=None, **admission):
        store = store or self.store
        run, key, number = timed_run.admit(store, run, start, **admission)
        store.sample(key, start, (100, 120, 20, 15))
        store.sample(key, start+3, (130, 120, 20, 15))
        store.flush(lap=(key, 1, start+3, 3), leaving=[key], reason='absent')
        return run, key, number

    @staticmethod
    def change(row, target):
        return dict(stint=row['id'], previous=row['vehicle'], target=target,
                    revision=row['revision'])

    def photo_stint(self, at, color, run=None, store=None, **admission):
        store = store or self.store
        run, key, _ = self.add(at, run, store, **admission)
        image = np.full((24, 36, 3), 40, np.uint8)
        image[4:-4, 4:-4] = color
        store.capture_photo(key, cv2.imencode('.jpg', image)[1].tobytes())
        store.flush()
        return run

    def assert_pairs(self, data, same, visible):
        self.assertEqual(data.get('pairs'), dict(same_car=same, co_visible=visible))

    def save_identity(self, url, **payload):
        response = self.client.post(url, json=payload)
        response.raise_for_status()
        return response.json()['identities']


class VehicleLibraryTests(VehicleLibraryCase):
    def test_batch_moves_every_lap_and_undo_can_restore_empty_entries(self):
        run, _, _ = self.add(0)
        self.add(5, run)
        self.add(10, run)
        before = read_history(self.store)
        target = before[0]['vehicle_id']
        self.assertEqual(self.client.post(self.url, json=dict(vehicle=target, name='Lime')).status_code, 200)
        moves = [self.change(row, target) for row in before[1:]]
        result = self.client.patch(self.url, json=dict(changes=moves)).json()
        self.assertEqual(len(result['identities']), 1)
        after = result['entries']
        self.assertEqual([e['vehicle_id'] for e in after], [target]*3)
        self.assertEqual([e['laps'] for e in after], [e['laps'] for e in before])
        # The library and the Run read one record for the joined car.
        report = self.client.get(f'/api/activities/{self.store.session}/runs/{run}/metrics').json()
        self.assertEqual([e['label'] for e in report['cars']], ['Lime']*3)
        self.assertEqual(len(report['laps']), 3)
        self.assertEqual(report['vehicles'], result['vehicles'])
        self.assertEqual([v['laps'] for v in result['vehicles']], [3])
        undo = [dict(self.change(a, b['vehicle_id']), undo=True) for a, b in zip(after[1:], before[1:])]
        self.assertEqual(self.client.patch(self.url, json=dict(changes=undo)).status_code, 200)
        self.assertEqual([e['vehicle_id'] for e in read_history(self.store)], [e['vehicle_id'] for e in before])
        self.assertEqual(self.client.patch(self.url, json=dict(changes=moves)).status_code, 409)

    def test_missing_vehicle_number_does_not_hide_other_stints(self):
        run, good, _ = self.add(0)
        _, orphan, _ = self.add(5, run)
        with self.store.catalogue.transaction(write=True) as db:
            db.execute('UPDATE stints SET vehicle=NULL WHERE id=?', (orphan,))
        row, = self.client.get(self.url).raise_for_status().json()['entries']
        self.assertEqual(row['id'], good)
        self.assertEqual(row['track_count'], 1)

    def test_directory_sees_split_and_name_inside_the_same_transaction(self):
        from src.web.services.practice_identity import record_change, visible_stint
        from src.web.services.vehicle_directory import VehicleDirectory

        _, stint, previous = self.add(0)
        with self.workspace.catalogue.transaction(write=True) as db:
            directory = VehicleDirectory(db, self.workspace, self.store.session)
            number = directory.ensure_number(None)
            row = visible_stint(db, self.store.session, stint)
            self.assertEqual(row['vehicle'], previous)
            record_change(db, row, number, learn=False, undo=False)
            [car] = directory.identities()
            self.assertEqual(car['number'], number)
            self.assertTrue(car['id'])
            directory.save_name(car['id'], 'Lime', cross_session=False)
            self.assertEqual(directory.identities(), [dict(car, name='Lime')])
            self.assertFalse(directory.shared(car['id']))

    def test_batch_issues_one_number_for_the_whole_selection(self):
        from src.web.services import vehicle_directory
        run, _, _ = self.add(0)
        for i in range(1, 12):
            self.add(5 * i, run)
        before = read_history(self.store)
        moves = [self.change(row, None) for row in before]
        with patch.object(vehicle_directory, 'add_entry', wraps=vehicle_directory.add_entry) as issue:
            response = self.client.patch(self.url, json=dict(changes=moves))
        response.raise_for_status()
        issue.assert_called_once()
        after = response.json()['entries']
        self.assertEqual(len({row['vehicle_id'] for row in after}), 1)
        self.assertNotIn(after[0]['vehicle_id'], {row['vehicle_id'] for row in before})
        self.assertEqual([row['laps'] for row in after], [row['laps'] for row in before])

    def test_partial_conflict_and_active_stint_roll_back_whole_batch(self):
        run, _, _ = self.add(0)
        self.add(5, run)
        self.add(1, run)
        timed_run.admit(self.store, run, 12)
        before = read_history(self.store)
        for bad in before[2:]:
            changes = [self.change(row, before[0]['vehicle_id']) for row in [before[1], bad]]
            self.assertEqual(self.client.patch(self.url, json=dict(changes=changes)).status_code, 409)
            self.assertEqual(read_history(self.store), before)

    def test_only_named_identities_can_be_selected_across_sessions(self):
        self.add(0)
        other = self.session('b')
        self.add(0, store=other)
        row = read_history(other)[0]
        path = '/api/practice/' + other.session + '/identities'
        private = read_history(self.store)[0]['vehicle_id']
        invalid = dict(changes=[self.change(row, private)])
        self.assertEqual(self.client.patch(path, json=invalid).status_code, 404)
        data = self.client.post(self.url, json=dict(name='Silver')).json()
        target = next(c['id'] for c in data['identities'] if c['name']=='Silver')
        self.assertNotEqual(row['vehicle_id'], target)
        payload = dict(changes=[self.change(row, target)])
        self.assertEqual(self.client.patch(path, json=payload).status_code, 200)
        self.assertEqual(read_history(other)[0]['vehicle_id'], target)
        self.assertEqual(read_history(self.store)[0]['vehicle_id'], private)

    def test_crop_is_scoped_and_data_only_never_saves_images(self):
        other = self.session('b')
        self.store.begin_run('all')
        for policy in ('data', 'photos'):
            live = Continuous(self.store, policy)
            live.arm([(0,0),(1279,0),(1279,719),(0,719)], [(600,0),(600,719)])
            for i in range(50):
                frame = np.full((720,1280,3), 45, np.uint8)
                if i >= 10:
                    x = 120 + 5*i
                    frame[80:95, x:x+24] = (100, 220, 140)
                live.frame(i/30, frame, b'')
            live.disconnect('stopped')
            row = read_history(self.store)[-1]
            url = self.url.replace('identities', 'photos/'+row['id'])
            response = self.client.get(url)
            self.assertEqual(self.client.get(url.replace(self.store.session, other.session)).status_code, 404)
            if policy == 'data':
                self.assertEqual(response.status_code, 204)
            else:
                self.assertEqual(response.status_code, 200)
                image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(image.shape[:2], (21, 30))

    def test_legacy_saved_clip_uses_stint_clock_and_handles_missing_video(self):
        run, stint, _ = self.add(1)
        path = self.store.reserve(run, 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        self.store.clip_state(path.name, 'saved')
        url = self.url.replace('identities', 'photos/' + stint)
        with patch('src.web.services.vehicle_library.cv2.VideoCapture') as capture:
            reader = capture.return_value
            reader.read.return_value = True, np.full((720, 1280, 3), 90, np.uint8)
            response = self.client.get(url)
            self.assertEqual(response.status_code, 200)
            reader.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 30)
            reader.release.assert_called_once()
        path.unlink()
        self.assertEqual(self.client.get(url).status_code, 204)

    def test_pairs_require_shared_samples_and_follow_withdrawal_and_undo(self):
        color = (40, 210, 80)
        run = self.photo_stint(0, color)
        self.photo_stint(0, color, run)  # Two shared samples, one pair.
        self.photo_stint(0.0001, color, run)  # Overlap without a common timestamp.
        self.photo_stint(0, color, run)  # Corrupt image.
        self.photo_stint(0, color, run)  # Never confirmed.
        rows = read_history(self.store)
        self.store.capture_photo(rows[3]['id'], b'broken jpeg')
        self.store.flush()
        self.assert_pairs(self.client.get(self.url).json(), 0, 0)

        def submit(changes, visible):
            response = self.client.patch(self.url, json=dict(changes=changes))
            response.raise_for_status()
            data = response.json()
            self.assert_pairs(data, 0, visible)
            return data['entries'][0]

        first = submit([self.change(r, r['vehicle_id']) for r in rows[:4]], 1)
        first = submit([dict(self.change(first, first['vehicle_id']), learn=False)], 0)
        submit([dict(self.change(first, first['vehicle_id']), undo=True)], 1)
        # An interior sample alone makes a second pair, without changing either interval.
        history = read_history(self.store)
        with self.store.catalogue.transaction(write=True) as db:
            db.executemany('INSERT INTO positions VALUES(?,1.5,120,120,20,15)',
                           [(r['id'],) for r in rows[1:3]])
        self.assert_pairs(self.client.get(self.url).json(), 0, 2)
        self.assertEqual(read_history(self.store), history)

    def test_named_car_pairs_across_runs_but_not_across_sessions(self):
        color = (40, 210, 80)
        for _ in range(3):
            self.photo_stint(0, color)
        a, b, c = read_history(self.store)
        car = a['vehicle_id']
        self.client.post(self.url, json=dict(vehicle=car, name='Lime')).raise_for_status()
        changes = [self.change(a, car), self.change(b, car), self.change(c, c['vehicle_id'])]
        result = self.client.patch(self.url, json=dict(changes=changes)).json()
        self.assert_pairs(result, 1, 0)

        other = self.session('b')
        self.photo_stint(0, color, store=other)
        url = self.url.replace(self.store.session, other.session)
        move = self.change(read_history(other)[0], car)
        result = self.client.patch(url, json=dict(changes=[move])).json()
        self.assertEqual(next(c['examples'] for c in result['identities'] if c['id'] == car), 3)
        self.assert_pairs(result, 0, 0)
        self.assert_pairs(self.client.get(self.url).json(), 1, 0)

    def test_scope_requires_strict_booleans_and_current_values(self):
        self.add(0)
        car = read_history(self.store)[0]['vehicle_id']
        payload = dict(vehicle=car, name='Lime', cross_session=False)
        for extra, status in [({}, 409), (dict(previous_cross_session=True), 409),
                              (dict(previous_cross_session=0), 422),
                              (dict(previous_cross_session=False, cross_session='false'), 422)]:
            with self.subTest(extra=extra):
                self.assertEqual(self.client.post(self.url, json={**payload, **extra}).status_code, status)
        [unnamed] = self.client.get(self.url).json()['identities']
        self.assertEqual(unnamed['name'], '')
        self.assertIs(unnamed['cross_session'], False)
        [named] = self.save_identity(self.url, **payload, previous_cross_session=False)
        self.assertIs(named['cross_session'], False)
        created = self.save_identity(self.url, vehicle=None, name='Silver', cross_session=False)
        self.assertIs(next(c for c in created if c['name'] == 'Silver')['cross_session'], False)

    def test_new_vehicle_shares_photos_only_by_explicit_choice(self):
        self.save_identity(self.url, name='Copper')
        self.save_identity(self.url, name='Gold', cross_session=True)
        other = self.session('b')
        url = self.url.replace(self.store.session, other.session)
        cars = self.client.get(url).json()['identities']
        self.assertEqual({c['name']: c['cross_session'] for c in cars}, {'Copper': False, 'Gold': True})

    def test_scope_rejects_a_previous_value_without_a_new_value(self):
        self.add(0)
        car = read_history(self.store)[0]['vehicle_id']
        for vehicle, name in ((car, 'Lime'), (None, 'Silver')):
            with self.subTest(name=name):
                before = self.client.get(self.url).json()
                payload = dict(vehicle=vehicle, name=name, previous_cross_session=False)
                self.assertEqual(self.client.post(self.url, json=payload).status_code, 409)
                self.assertEqual(self.client.get(self.url).json(), before)

    def test_photo_scope_survives_a_name_only_edit(self):
        self.add(0)
        self.add(5)
        a, b = [r['vehicle_id'] for r in read_history(self.store)]
        with self.store.catalogue.transaction(write=True) as db:
            db.executemany('UPDATE practice_vehicles SET name=? WHERE id=?', [('Lime', a), ('Blue', b)])
        before = self.store.catalogue.path.read_bytes()
        cars = self.client.get(self.url).json()['identities']
        self.assertEqual(self.store.catalogue.path.read_bytes(), before)
        self.assertTrue(all(c['cross_session'] is True for c in cars))
        self.save_identity(self.url, vehicle=a, previous='Lime', name='Lime',
                           previous_cross_session=True, cross_session=False)
        stale = dict(vehicle=a, previous='Lime', name='Lost', cross_session=True)
        for extra in ({}, dict(previous_cross_session=True)):
            self.assertEqual(self.client.post(self.url, json={**stale, **extra}).status_code, 409)
        self.save_identity(self.url, vehicle=a, previous='Lime', name='Fern')
        cars = self.client.get(self.url).json()['identities']
        self.assertEqual({c['name']: c['cross_session'] for c in cars}, {'Fern': False, 'Blue': True})

    def test_cross_session_switch_controls_suggestions_but_not_manual_assignment(self):
        green = (40, 210, 80)
        self.photo_stint(0, green)
        [row] = read_history(self.store)
        car = row['vehicle_id']
        [named] = self.save_identity(self.url, vehicle=car, name='Lime')
        self.assertIs(named['cross_session'], True)
        self.client.patch(self.url, json=dict(changes=[self.change(row, car)])).raise_for_status()
        other = self.session('b')
        url = self.url.replace(self.store.session, other.session)
        run = self.photo_stint(0, (40, 40, 220), store=other)
        self.photo_stint(5, green, run, other)
        red, pending = read_history(other)
        change = self.change(red, red['vehicle_id'])
        shared = self.client.patch(url, json=dict(changes=[change])).json()
        self.assertEqual(shared['entries'][1]['suggestion'], car)

        def toggle(enabled):
            return self.save_identity(self.url, vehicle=car, previous='Lime', name='Lime',
                                      previous_cross_session=not enabled, cross_session=enabled)[0]

        self.assertEqual(toggle(False)['examples'], 1)
        private = self.client.get(url).json()
        self.assertNotIn('suggestion', private['entries'][1])
        self.assertEqual(next(c['examples'] for c in private['identities'] if c['id'] == car), 0)
        move = self.change(pending, car)
        moved = self.client.patch(url, json=dict(changes=[move])).json()
        self.assertEqual(moved['entries'][1]['vehicle_id'], car)
        self.assertTrue(moved['entries'][1]['confirmed'])
        self.assertEqual(moved['entries'][1]['laps'], pending['laps'])
        self.assertEqual(next(c['examples'] for c in moved['identities'] if c['id'] == car), 1)
        self.assertEqual(toggle(True)['examples'], 2)
        self.assert_pairs(self.client.get(url).json(), 0, 0)
        self.assertEqual(toggle(False)['examples'], 1)
        self.assertEqual(self.client.get(url).json()['entries'], moved['entries'])

    def test_private_foreign_photos_never_consume_local_car_or_view_slots(self):
        from src.web.services.reid_feedback import MAX_CARS, MAX_VIEWS
        color = (40, 210, 80)
        run = self.photo_stint(0, color)
        self.photo_stint(5, color, run)
        self.photo_stint(10, color, run)
        a, b, rival = read_history(self.store)
        car = a['vehicle_id']
        self.save_identity(self.url, vehicle=car, name='Lime', previous_cross_session=False, cross_session=False)
        changes = [self.change(a, car), self.change(b, car), self.change(rival, rival['vehicle_id'])]
        self.client.patch(self.url, json=dict(changes=changes)).raise_for_status()

        # Newer private labels fill both limits if filtered after ranking.
        other = self.session('b')
        url = self.url.replace(self.store.session, other.session)
        run = None
        for i in range(MAX_VIEWS + MAX_CARS - 1):
            run = self.photo_stint(i * 5, color, run, other)
        rows = read_history(other)
        changes = [self.change(r, car) for r in rows[:MAX_VIEWS]]
        for i, row in enumerate(rows[MAX_VIEWS:]):
            self.save_identity(url, vehicle=row['vehicle_id'], name=f'Private {i}',
                               previous_cross_session=False, cross_session=False)
            changes.append(self.change(row, row['vehicle_id']))
        self.client.patch(url, json=dict(changes=changes)).raise_for_status()
        result = self.client.get(self.url).json()
        self.assertEqual({c['id']: c['examples'] for c in result['identities'] if c['examples']},
                         {car: 2, rival['vehicle_id']: 1})
        self.assertTrue(all(r['confirmed'] for r in result['entries']))
        self.assert_pairs(result, 1, 0)

    def test_pair_timeout_keeps_training_and_undo_available(self):
        run = None
        for start in (0, 0, 0.0001, 0.0002):
            run = self.photo_stint(start, (40, 210, 80), run)
        rows = read_history(self.store)
        with self.store.catalogue.transaction(write=True) as db:
            db.executemany('INSERT INTO positions VALUES(?,?,120,120,20,15)',
                           ((r['id'], r['started'] + i / 1000) for r in rows for i in range(1, 2001)))

        def submit(changes, examples):
            response = self.client.patch(self.url, json=dict(changes=changes))
            response.raise_for_status()
            data = response.json()
            self.assertIsNone(data['pairs'])
            self.assertEqual(sum(c['examples'] for c in data['identities']), examples)
            return data['entries'][-1]

        with patch('src.web.services.reid_feedback.PAIR_QUERY_SECONDS', 0):
            last = submit([self.change(r, r['vehicle_id']) for r in rows], 4)
            submit([dict(self.change(last, last['vehicle_id']), undo=True)], 3)
        self.assert_pairs(self.client.get(self.url).json(), 0, 1)

    def test_co_visible_pairs_respect_the_training_car_limit(self):
        from src.web.services.reid_feedback import MAX_CARS
        run = None
        for _ in range(MAX_CARS + 1):
            run = self.photo_stint(0, (40, 210, 80), run)
        changes = [self.change(r, r['vehicle_id']) for r in read_history(self.store)]
        data = self.client.patch(self.url, json=dict(changes=changes)).json()
        self.assert_pairs(data, 0, comb(MAX_CARS, 2))

    def test_feedback_is_explicit_reversible_and_does_not_relabel_predictions(self):
        run = self.photo_stint(0, (40, 210, 80))
        self.photo_stint(5, (40, 40, 220), run)
        self.photo_stint(10, (40, 209, 80), run)
        self.photo_stint(1, (40, 209, 80), run)
        before = self.client.get(self.url).json()['entries']
        self.assertFalse(any(r.get('suggestion') for r in before))
        labels = [self.change(r, r['vehicle_id']) for r in before[:2]]
        result = self.client.patch(self.url, json=dict(changes=labels)).json()
        self.assertEqual(sum(c['examples'] for c in result['identities']), 2)
        rows = self.client.get(self.url).json()['entries']
        self.assertEqual(rows[2]['suggestion'], before[0]['vehicle_id'])
        self.assertNotIn('suggestion', rows[3])  # Overlaps the suggested identity.
        self.assertNotIn('confirmed', rows[2])
        self.assertEqual(rows[2]['vehicle_id'], before[2]['vehicle_id'])
        accepted = self.change(rows[2], rows[2]['suggestion'])
        result = self.client.patch(self.url, json=dict(changes=[accepted])).json()
        self.assertEqual(sum(c['examples'] for c in result['identities']), 3)
        self.assertTrue(result['entries'][2]['confirmed'])
        self.assert_pairs(result, 1, 0)
        undo = dict(self.change(result['entries'][2], before[2]['vehicle_id']), undo=True)
        result = self.client.patch(self.url, json=dict(changes=[undo])).json()
        self.assertEqual(sum(c['examples'] for c in result['identities']), 2)
        self.assertNotIn('confirmed', result['entries'][2])
        self.assert_pairs(result, 0, 0)
        remove = dict(self.change(rows[0], rows[0]['vehicle_id']), learn=False)
        result = self.client.patch(self.url, json=dict(changes=[remove])).json()
        self.assertEqual(sum(c['examples'] for c in result['identities']), 1)
        self.assertFalse(any(r.get('suggestion') for r in result['entries']))
        self.assertEqual([r['laps'] for r in result['entries']], [r['laps'] for r in before])
        self.assertEqual(self.client.patch(self.url, json=dict(changes=labels)).status_code, 409)

    def test_undo_restores_the_original_training_order_after_a_later_edit(self):
        for i in range(3):
            self.photo_stint(i * 5, (40, 210, 80))
        def submit(row, **options):
            change = dict(self.change(row, row['vehicle_id']), **options)
            response = self.client.patch(self.url, json=dict(changes=[change]))
            response.raise_for_status()
            return response.json()['entries']
        rows = read_history(self.store)
        rows = submit(rows[0])
        rows = submit(rows[1])
        rows = submit(rows[1], learn=False)
        self.assertFalse(rows[1].get('confirmed'))
        rows = submit(rows[2])
        rows = submit(rows[1], undo=True)
        self.assertTrue(all(r['confirmed'] for r in rows))
        with self.store.catalogue.transaction() as db:
            ranked = [r[0] for r in db.execute('SELECT stint FROM practice_feedback ORDER BY rowid')]
        self.assertEqual(ranked, [r['id'] for r in rows])

    def test_training_respects_named_scope_trash_and_ambiguous_photos(self):
        self.photo_stint(0, (30, 220, 30))
        self.photo_stint(5, (30, 220, 30))
        other = self.session('b')
        self.photo_stint(0, (30, 220, 30), store=other)
        url = '/api/practice/' + other.session + '/identities'
        rows = read_history(self.store)
        labels = [self.change(r, r['vehicle_id']) for r in rows]
        self.client.patch(self.url, json=dict(changes=labels)).raise_for_status()
        self.assertEqual(sum(c['examples'] for c in self.client.get(url).json()['identities']), 0)
        for i, row in enumerate(rows):
            self.client.post(self.url, json=dict(vehicle=row['vehicle_id'], name='Green'+str(i))).raise_for_status()
        result = self.client.get(url).json()
        self.assertEqual(sum(c['examples'] for c in result['identities']), 2)
        self.assertNotIn('suggestion', result['entries'][0])
        from dataclasses import replace
        activity, version = self.workspace.catalogue.get(self.store.session)
        with self.assertRaisesRegex(ValueError, 'Trash'):
            self.workspace.catalogue.save(replace(activity, runs=()), version)
        self.assertEqual(self.workspace.catalogue.get(activity.id), (activity, version))
        hidden = []
        for _ in activity.runs:
            entry, _ = self.workspace.catalogue.move_to_trash(*self.workspace.catalogue.get(activity.id), 0)
            hidden.append(entry)
        self.assertEqual(self.workspace.catalogue.get(activity.id)[0].runs, ())
        self.assertEqual(sum(c['examples'] for c in self.client.get(url).json()['identities']), 0)
        for entry in hidden:
            self.workspace.catalogue.restore(entry)
        self.assertEqual(sum(c['examples'] for c in self.client.get(url).json()['identities']), 2)

    def test_reassignment_replaces_the_label_and_bounds_the_training_window(self):
        from src.web.services.reid_feedback import MAX_VIEWS
        run = None
        for i in range(MAX_VIEWS + 2):
            run = self.photo_stint(i*5, (40, 210, 80), run)
        rows = read_history(self.store)
        first, second = rows[0]['vehicle_id'], rows[1]['vehicle_id']
        # Keep the second target in the directory after all its evidence moves to the first.
        self.save_identity(self.url, vehicle=second, name='Second')
        changes = [self.change(row, first) for row in rows]
        result = self.client.patch(self.url, json=dict(changes=changes)).raise_for_status().json()
        self.assertEqual({c['id']: c['examples'] for c in result['identities']}, {first: MAX_VIEWS, second: 0})
        self.assert_pairs(result, comb(MAX_VIEWS, 2), 0)
        self.assertTrue(all(row['confirmed'] for row in result['entries']))
        changes = [self.change(row, second) for row in result['entries'][-3:]]
        result = self.client.patch(self.url, json=dict(changes=changes)).json()
        self.assertEqual({c['id']: c['examples'] for c in result['identities']},
                         {first: MAX_VIEWS - 1, second: 3})
        self.assert_pairs(result, comb(MAX_VIEWS - 1, 2) + comb(3, 2), 0)
        self.assertEqual(sum(len(row['laps']) for row in result['entries']), len(rows))
