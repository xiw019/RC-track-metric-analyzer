"""Recorded track ownership shares vehicles with Live without changing measurements."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from browser_fixture import seed
from run_fixture import LOCAL, act_as, publish_tracks, saved_source
from src.web.api import create_api
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.practice_store import PracticeStore
from src.web.services.assignments import assigned_vehicles
from src.web.services.recording_store import RecordingStore
import timed_run


def change(track=7, revision=0, vehicle=None, *, undo=False):
    return dict(track=track, revision=revision, vehicle=vehicle, undo=undo)


class RecordedAssignments(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.asset, self.car, self.video = seed(self.root)
        self.store = RecordingStore(self.root)
        self.ws = ActivityWorkspace(self.store, 'local')
        self.session, self.run, self.link = self.import_session()
        self.owner = (self.session, self.run, self.link)
        self.url = self.path(*self.owner)
        self.live = '/api/activities/' + self.session + '/vehicles'

    def import_session(self):
        session, _ = self.ws.import_session('Practice', date(2026, 12, 22), self.asset)
        run, = session.runs
        link, = run.sources
        self.publish(link.id, self.car)
        return session.id, run.id, link.id

    def publish(self, link, *cars, end_frame=None):
        if end_frame is None:
            end_frame = self.video['frames'] - 1
        return publish_tracks(self.store, 'local', link, dict(
            video=dict(self.video, id=link), start_frame=0, end_frame=end_frame, cars=list(cars)))

    def samples(self):
        source = saved_source(self.store, 'local', self.link)
        return source.tracks_file(source.analysis().id)

    @staticmethod
    def path(session, run, link):
        return f'/api/activities/{session}/vehicles?source={link}'

    def desktop(self):
        with patch.dict('os.environ', RC_STUDIO_DATA=str(self.root)):
            app = create_api(serve_frontend=False)
        return TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000))

    def read(self, client, url=None):
        return client.get(url or self.url).raise_for_status().json()

    @staticmethod
    def batch(state, *changes, new_name=None):
        """Address each track by its car ID. A new name applies to every change without a vehicle."""
        analysis = state['version'].partition(':')[0]
        cars = []
        for item in changes:
            edit = dict(item, car=f"{state['source']}/{analysis}/{item['track']}")
            del edit['track']
            if new_name is not None and edit['vehicle'] is None and not edit['undo']:
                edit['vehicle'] = 'new'
            cars.append(edit)
        return dict(version=state['version'], changes=cars, new_name=new_name)

    def save(self, client, state, *changes, status=200, **options):
        url = self.path(state['session_id'], None, state['source'])
        response = client.patch(url, json=self.batch(state, *changes, **options))
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def assigned(self, version, owner=None):
        with self.ws.catalogue.transaction() as db:
            session, _, link = owner or self.owner
            cars = {f"{link}/{version.partition(':')[0]}/{track}": track for track in (7, 8, 9)}
            return {cars[car]: vehicle for car, vehicle in assigned_vehicles(db, session, list(cars)).items()}

    @staticmethod
    def track(state, **changes):
        """The expected row of the only track after the given changes."""
        return [dict(state['entries'][0], **changes)]

    def test_recording_only_directory_survives_undo_reopen_and_cross_session_rename(self):
        other = self.import_session()
        library = f'/api/activities/{other[0]}/vehicles'
        with self.desktop() as client, patch.object(
            PracticeStore, '__init__', side_effect=AssertionError('Recording identity edits opened a capture store')
        ):
            self.assertEqual(self.read(client, self.live + '/summary'), dict(cars=0, stints=0))
            for invalid in ('A' * 61, 'Car\n1'):
                self.assertEqual(client.post(self.live, json=dict(name=invalid)).status_code, 422)
                self.save(client, self.read(client), change(), new_name=invalid, status=422)
            first = self.save(client, self.read(client), change(), new_name='Copper')
            car, = first['identities']
            self.assertEqual(self.read(client, self.live + '/summary'), dict(cars=1, stints=0))
            self.assertEqual(self.read(client, self.live)['identities'][0]['number'], 1)
            elsewhere, = self.read(client, library)['identities']
            self.assertEqual((elsewhere['id'], elsewhere['number']), (car['id'], None))
            self.assertFalse(elsewhere['cross_session'])
            another = self.save(client, self.read(client, self.path(*other)), change(), new_name='First')
            self.save(client, another, change(revision=1, vehicle=car['id']))
            rename = dict(vehicle=car['id'], previous='Copper', name='Indigo', previous_cross_session=False,
                          cross_session=True, previous_shell_revision=1, new_shell=True)
            client.post(library, json=rename).raise_for_status()
            self.assertEqual(client.post(self.live, json=rename).status_code, 409)
            self.save(client, first, change(revision=1, undo=True))
        with self.desktop() as client:
            for path, number in [(self.live, 1), (library, 2)]:
                directory = self.read(client, path)
                self.assertEqual(directory['entries'], [])
                current = next(x for x in directory['identities'] if x['id'] == car['id'])
                self.assertEqual((current['name'], current['number']), ('Indigo', number))
                self.assertTrue(current['cross_session'])
                self.assertEqual(current['shell_revision'], 2)
            self.assertIsNone(self.read(client)['entries'][0]['vehicle_id'])
            with self.ws.catalogue.transaction() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM stints").fetchone()[0], 0)
            journal = PracticeStore(self.ws, self.session)
            journal.prepare()
            run, stint, _ = timed_run.admit(journal, None, 0, vehicle=1)
            timed_run.finish(journal, run, 'stopped', leaving=[stint])
            self.assertFalse(self.read(client, self.live)['entries'][0].get('previous_shell'))

    def test_anonymous_car_needs_current_visible_evidence(self):
        journal = PracticeStore(self.ws, self.session)
        journal.prepare()
        run, stint, _ = timed_run.admit(journal, None, 0)
        timed_run.finish(journal, run, 'stopped', leaving=[stint])
        with self.desktop() as client:
            car, = self.read(client)['identities']
            first = self.save(client, self.read(client), change(vehicle=car['id']))
            self.ws.catalogue.move_to_trash(*self.ws.catalogue.get(self.session), 1)
            self.assertEqual(self.read(client, self.live + '/summary'), dict(stints=0, cars=1))
            self.assertEqual(self.read(client, self.live)['identities'][0]['id'], car['id'])
            trash, _ = self.ws.catalogue.move_to_trash(*self.ws.catalogue.get(self.session), 0)
            self.assertEqual(self.read(client, self.live)['identities'], [])
            self.ws.catalogue.restore(trash)
            cleared = self.save(client, first, change(revision=1))
            self.assertEqual(self.read(client, self.live)['identities'], [])
            self.save(client, cleared, change(revision=2, undo=True))
            self.assertEqual(len(self.read(client, self.live)['identities']), 1)
            self.publish(self.link, self.car)
            self.assertEqual(self.read(client, self.live + '/summary'), dict(stints=0, cars=0))
            self.assertEqual(self.read(client, self.live)['identities'], [])
            self.assertEqual(self.read(client)['identities'], [])
            self.assertEqual(client.post(self.live, json=dict(vehicle=car['id'], name='Stale')).status_code, 409)

    def test_directory_belongs_to_its_owner_and_follows_its_session_through_trash(self):
        app = create_api(self.root, serve_frontend=False)
        with TestClient(app, **LOCAL) as client:
            for name, status in [('other', 404), ('local', 200)]:
                act_as(app, name)
                self.assertEqual(client.get(self.live).status_code, status)
                self.assertEqual(client.post(self.live, json=dict(name='Mint', cross_session=False)).status_code, status)
            car, = self.read(client, self.live)['identities']
            self.assertIsNone(car['number'])
            self.save(client, self.read(client), change(vehicle=car['id']))
            self.assertEqual(self.read(client, self.live)['identities'][0]['number'], 1)
            trash, _ = self.ws.catalogue.move_to_trash(*self.ws.catalogue.get(self.session), None)
            self.assertEqual(client.get(self.live).status_code, 404)
            self.assertEqual(client.post(self.live, json=dict(name='Other')).status_code, 404)
            self.ws.catalogue.restore(trash)
            self.assertEqual(self.read(client, self.live)['identities'][0]['name'], 'Mint')

    def test_alias_changes_edit_version_but_retains_identity_and_undo(self):
        with self.desktop() as client:
            linked = self.save(client, self.read(client), change(), new_name='Copper')
            version = linked['version']
            client.patch(f'/api/videos/{self.link}/cars/7', headers={'X-RC-Tracks': version},
                         json={'name': 'Orange'}).raise_for_status()
            after = self.read(client)
            self.assertEqual(after['version'], version + ':1')
            self.assertEqual(after['entries'], self.track(linked, name='Orange'))
            self.assertEqual(self.assigned(after['version']), self.assigned(version))
            undo = change(revision=1, undo=True)
            self.save(client, linked, undo, status=409)
            self.assertIsNone(self.save(client, after, undo)['entries'][0]['vehicle_id'])

    def test_recording_first_offline_clear_and_undo_survive_restart_and_reserve_numbers(self):
        samples = self.samples()
        original = samples.read_bytes()
        (self.ws.home / 'videos').rename(self.root / 'offline')
        with self.desktop() as client:
            initial = self.read(client)
            version = initial['version']
            self.assertEqual(initial, dict(
                session_id=self.session, source=self.link, version=version, can_clear=True, identities=[],
                entries=[dict(id=f'{self.link}/{version}/7', run=self.run, name='Amber', vehicle_id=None,
                              on_track=False, revision=0, review=True, can_undo=False)]))
            self.assertEqual(self.assigned(version), {})
            result = self.save(client, initial, change(), new_name=' Amber ')
            car, = result['identities']
            self.assertEqual((car['number'], car['name']), (1, 'Amber'))
            self.assertEqual(self.assigned(version), {7: car})
            self.assertEqual(self.assigned(version + ':3'), {7: car})
            assigned = dict(vehicle_id=car['id'], review=False, can_undo=True)
            self.assertEqual(result['entries'], self.track(initial, revision=1, **assigned))
            cleared = self.save(client, result, change(revision=1))
            self.assertEqual(self.assigned(version), {})
            self.assertIsNone(cleared['entries'][0]['vehicle_id'])
        with self.desktop() as client:
            self.assertEqual(self.read(client), cleared)
            restored = self.save(client, cleared, change(revision=2, undo=True))
            self.assertEqual(restored['entries'], self.track(initial, revision=3, **assigned))
            self.save(client, result, change(revision=1), status=409)
            empty = self.save(client, restored, change(revision=3, undo=True))
            self.assertEqual(empty['entries'], self.track(initial, revision=4))
            self.save(client, empty, change(revision=4, undo=True), status=409)
            journal = PracticeStore(self.ws, self.session)
            journal.prepare()
            run, stint, number = timed_run.admit(journal, None, 0)
            self.assertEqual(number, 2)
            timed_run.finish(journal, run, 'stopped', leaving=[stint])
            live = client.get(self.live).raise_for_status().json()
            shared = next(i for i in live['identities'] if i['id'] == car['id'])
            self.assertEqual(shared['number'], 1)
            self.assertFalse(shared['cross_session'])
            self.assertEqual(self.read(client)['identities'], [
                {k: identity[k] for k in ('id', 'name', 'number')} for identity in live['identities']
            ])
            live_id = live['entries'][0]['vehicle_id']
            self.save(client, empty, change(revision=4, vehicle=live_id))
            self.assertEqual(self.assigned(version), {7: dict(id=live_id, name='', number=2)})
        self.assertEqual(original, samples.read_bytes())

    def test_only_named_cars_cross_sessions_and_source_history_is_private(self):
        journal = PracticeStore(self.ws, self.session)
        journal.prepare()
        run, stint, _ = timed_run.admit(journal, None, 0)
        timed_run.finish(journal, run, 'stopped', leaving=[stint])
        other = self.import_session()
        session, version = self.ws.catalogue.get(self.session)
        session, _ = self.ws.attach(session.id, self.run, self.asset, 0, 100, version)
        second = session.runs[0].sources[-1].id
        self.publish(second, dict(self.car, samples=self.car['samples'][:101]), end_frame=100)
        with self.desktop() as client:
            here = self.read(client)
            private, = here['identities']
            self.save(client, here, change(vehicle=private['id']))
            self.assertEqual(self.assigned(here['version']), {7: private})
            elsewhere = self.read(client, self.path(*other))
            self.assertEqual(elsewhere['identities'], [])
            self.save(client, elsewhere, change(vehicle=private['id']), status=404)
            created = self.save(client, elsewhere, change(), new_name='Lime')
            global_car, = created['identities']
            second_view = self.read(client, self.path(self.session, self.run, second))
            self.assertEqual(second_view['entries'], self.track(here, id=f"{second}/{second_view['version']}/7"))
            self.assertIn(dict(global_car, number=None), second_view['identities'])
            self.save(client, second_view, change(), new_name='lIME', status=409)
            self.save(client, second_view, change(vehicle=global_car['id']))
            self.assertEqual(self.assigned(second_view['version'], (self.session, self.run, second)),
                             {7: dict(global_car, number=2)})
            self.assertEqual(self.assigned(here['version']), {7: private})
            self.assertEqual(self.assigned(created['version'], other), {7: global_car})
            for wrong in [(other[0], self.run, self.link), (self.session, self.run, other[2])]:
                self.assertEqual(client.get(self.path(*wrong)).status_code, 404)
                self.assertEqual(self.assigned(here['version'], wrong), {})

    def test_batch_overlap_inclusive_endpoints_and_conflicts_roll_back_every_change(self):
        parts = [dict(self.car, id=i, samples=self.car['samples'][start:end])
                 for i, start, end in [(7, 0, 10), (8, 10, 20), (9, 19, 30)]]
        self.publish(self.link, *parts)
        with self.desktop() as client:
            initial = self.read(client)
            for tracks in [(8, 9), (7, 7)]:
                self.save(client, initial, *map(change, tracks), new_name='Blue', status=409)
                self.assertEqual(self.read(client), initial)
            blue = self.save(client, initial, change(7), change(8), new_name='Blue')
            vehicle = blue['identities'][0]['id']
            self.assertEqual([t['vehicle_id'] for t in blue['entries']], [vehicle, vehicle, None])
            self.save(client, blue, change(7, 1), change(9, 0, vehicle), status=409)
            self.save(client, blue, change(9), change(7), new_name='Red', status=409)
            self.assertEqual(self.read(client), blue)
            moved = self.save(client, blue, change(9, 0, vehicle), change(8, 1))
            self.save(client, moved, change(8, 2, undo=True), status=409)
            self.assertEqual(self.read(client), moved)

    def test_reanalysis_with_identical_track_ids_does_not_inherit_a_correction(self):
        with self.desktop() as client:
            initial = self.read(client)
            first = self.save(client, initial, change(), new_name='First')
            self.publish(self.link, self.car)
            fresh = self.read(client)
            self.assertNotEqual(first['version'], fresh['version'])
            self.assertEqual(fresh['entries'], self.track(initial, id=f"{self.link}/{fresh['version']}/7"))
            self.assertEqual(self.assigned(fresh['version']), {})
            self.save(client, first, change(revision=1), status=409)
            self.save(client, fresh, change(undo=True), status=409)
            # The version, the spans and the write share one snapshot. A rerun just before it is a conflict.
            self.publish(self.link, dict(self.car, id=8))
            self.save(client, fresh, change(), new_name='Stale', status=409)
            replaced = self.read(client)
            self.assertEqual(replaced['identities'], first['identities'])
            self.assertEqual(replaced['entries'], self.track(initial, id=f"{self.link}/{replaced['version']}/8"))

    def test_only_observed_intervals_can_be_assigned_and_invalid_batches_leave_no_trace(self):
        samples = self.car['samples']
        self.publish(self.link, dict(self.car, samples=[samples[0], dict(samples[1], observed=False)]),
                     dict(self.car, id=8, samples=samples[1:]), dict(self.car, id=9, samples=[]))
        # The observed bounds were saved with the analysis. Assigning never opens the samples.
        self.samples().unlink()
        with self.desktop() as client:
            initial = self.read(client)
            self.save(client, initial, change(9), new_name='Empty', status=409)
            self.save(client, initial, change(42), new_name='Missing', status=404)
            self.save(client, initial, change(undo=True), new_name='Mixed', status=409)
            self.save(client, initial, change(vehicle='a' * 24), new_name='Ambiguous', status=409)
            self.save(client, initial, change(), new_name='  ', status=409)
            car = initial['entries'][0]['id']
            for invalid in (dict(car=7, revision=0, vehicle=None), dict(car=car, vehicle=None), dict(car=car, revision=0)):
                body = dict(version=initial['version'], changes=[invalid])
                self.assertEqual(client.patch(self.url, json=body).status_code, 422)
            self.save(client, initial, status=422)
            self.assertEqual(self.read(client), initial)
            done = self.save(client, initial, change(), change(8), new_name='Blue')
            self.assertEqual(self.assigned(done['version']), {t: done['identities'][0] for t in (7, 8)})

    def test_concurrent_assignment_has_one_winner_and_no_orphan_identity(self):
        with self.desktop() as client:
            state = self.read(client)
            barrier = Barrier(2)

            def race(name):
                barrier.wait(timeout=5)
                return client.patch(self.url, json=self.batch(state, change(), new_name=name)).status_code

            with ThreadPoolExecutor(2) as workers:
                self.assertCountEqual(list(workers.map(race, ['Blue', 'Red'])), [200, 409])
            final = self.read(client)
            car, = final['identities']
            self.assertEqual(final['entries'][0]['vehicle_id'], car['id'])
            self.assertEqual(car['number'], 1)

    def test_trash_hides_assignments_and_restore_preserves_history(self):
        with self.desktop() as client:
            state = self.save(client, self.read(client), change(), new_name='Blue')
            session = '/api/activities/' + self.session
            version = client.get(session).raise_for_status().json()['version']
            trash = client.post(session + '/runs/' + self.run + '/trash',
                                json=dict(version=version)).raise_for_status().json()
            self.assertEqual(client.get(self.url).status_code, 404)
            self.save(client, state, change(revision=1), status=404)
            self.assertEqual(self.read(client, session + '/standings')['entries'], [])
            client.post('/api/activity-trash/' + trash['id'] + '/restore').raise_for_status()
            self.assertEqual(self.read(client), state)
            self.assertEqual(self.assigned(state['version']), {7: state['identities'][0]})
