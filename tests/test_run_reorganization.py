"""One outing can have live timing and several analyses of the same driving."""

import json
import sqlite3
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from browser_fixture import seed
from mixed_run_fixture import seed_mixed
from src.web.api import create_api
from src.web.services import result_service
from src.web.services.practice_store import PracticeStore
import timed_run


class MixedRunTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        seed(self.root)
        workspace, session, other, self.other_version = seed_mixed(self.root)
        self.workspace = workspace
        self.store = workspace.store
        self.catalogue = workspace.catalogue
        self.media = workspace.home / 'videos'
        run = session.runs[0].id
        self.a, self.b = [link.id for link in session.runs[0].sources]
        self.tracks = workspace.home / 'studio' / self.a / 'tracks.json'
        self.shared = other.runs[0].sources[0].id
        self.owner = (session.id, run)
        self.home = '/api/activities/' + session.id
        self.run = self.home + '/runs/' + run
        self.other = f'/api/activities/{other.id}/runs/{other.runs[0].id}'
        self.wrong = f'/api/activities/{other.id}/runs/{run}'
        self.practice = f'/api/practice/{session.id}'
        self.live = self.practice + '/runs/' + run
        self.library = self.practice + '/identities'

    def desktop(self):
        with patch.dict('os.environ', RC_STUDIO_DATA=str(self.root)):
            app = create_api(desktop=True, serve_frontend=False)
        return TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000))

    def live_laps(self, client):
        data = client.get(self.live).raise_for_status().json()
        self.assertEqual([lap['duration'] for lap in data['laps']], [3, 4])
        return data['laps']

    def recording(self, client, run, link):
        saved = client.get(f'{run}/sources/{link}/report').raise_for_status().json()
        car, = saved['result']['cars']
        self.assertEqual(len(car['laps']), 2)
        return car['name'], car['laps']

    def trash(self, client):
        version = client.get(self.home).raise_for_status().json()['version']
        entry = client.post(self.run + '/trash', json=dict(version=version)).raise_for_status().json()
        return '/api/activity-trash/' + entry['id'] + '/restore'

    def correction(self, client):
        first, second = client.get(self.library).raise_for_status().json()['entries']
        change = dict(stint=second['id'], previous=second['vehicle'], target=first['vehicle_id'], revision=0)
        undo = dict(change, previous=first['vehicle'], target=second['vehicle_id'], revision=1, undo=True)
        return change, undo

    def test_correct_reopen_undo_and_restore_without_media(self):
        with self.desktop() as client:
            for link in (self.a, self.b, self.shared):
                # Prepare durable camera geometry before disconnecting both cameras.
                client.get('/api/videos/' + link + '/results').raise_for_status()
            views = [(self.run, self.a), (self.run, self.b), (self.other, self.shared)]
            reports = [self.recording(client, *view) for view in views]
            self.assertEqual([r[0] for r in reports], ['Front', 'Side', 'Evening'])
            laps = self.live_laps(client)
            change, undo = self.correction(client)
            client.patch(self.library, json=dict(changes=[change])).raise_for_status()

        self.media.rename(self.root / 'disconnected')
        with self.desktop() as client:
            rows = client.get(self.library).raise_for_status().json()['entries']
            self.assertEqual([row['vehicle_id'] for row in rows], [change['target']] * 2)
            self.assertEqual(self.live_laps(client), laps)
            client.patch(self.library, json=dict(changes=[undo])).raise_for_status()
            self.assertEqual(client.patch(self.library, json=dict(changes=[change])).status_code, 409)
            restore = self.trash(client)
            self.assertEqual(client.get(self.live).status_code, 404)
            self.assertEqual(client.get(f'{self.run}/sources/{self.a}/report').status_code, 404)
            self.assertEqual(self.recording(client, *views[2]), reports[2])

        with self.desktop() as client:
            client.post(restore).raise_for_status()
            rows = client.get(self.library).raise_for_status().json()['entries']
            self.assertEqual([row['vehicle_id'] for row in rows], [change['target'], undo['target']])
            self.assertEqual([row['revision'] for row in rows], [0, 2])
            self.assertEqual(self.live_laps(client), laps)
            self.assertEqual([self.recording(client, *view) for view in views], reports)

        (self.root / 'disconnected').rename(self.media)
        with self.desktop() as client:
            for (_, link), (name, measured) in zip(views, reports, strict=True):
                car, = client.get(f'/api/videos/{link}/results').raise_for_status().json()['cars']
                self.assertEqual((car['name'], car['laps']), (name, measured))

    def test_stale_window_cannot_target_a_retired_number_but_undo_can_restore_it(self):
        with self.desktop() as first, self.desktop() as second:
            change, undo = self.correction(first)
            original = second.get(self.library).raise_for_status().json()['entries']
            retired = original[1]['vehicle_id']
            stale = dict(stint=original[0]['id'], previous=original[0]['vehicle'], revision=0, target=retired)
            first.patch(self.library, json=dict(changes=[change])).raise_for_status()
            self.assertEqual(second.patch(self.library, json=dict(changes=[stale])).status_code, 404)
            restored = first.patch(self.library, json=dict(changes=[undo])).raise_for_status().json()
            self.assertEqual([r['vehicle_id'] for r in restored['entries']], [r['vehicle_id'] for r in original])

    def test_no_unversioned_assignment_after_undo(self):
        with self.desktop() as client:
            change, undo = self.correction(client)
            for action in (change, undo):
                client.patch(self.library, json=dict(changes=[action])).raise_for_status()
            rows = client.get(self.library).raise_for_status().json()['entries']
            stale = client.put(self.practice + '/' + change['stint'],
                               json=dict(previous=change['previous'], vehicle=undo['previous']))
            self.assertIn(stale.status_code, (404, 405))
            self.assertEqual(client.get(self.library).json()['entries'], rows)

    def test_adopt_one_result_without_combining_clocks_or_leaking_across_runs(self):
        url = self.run + '/results'
        with self.desktop() as client:
            response = client.get(url)
            self.assertEqual(response.status_code, 200, response.text)
            initial = response.json()
            self.assertEqual((initial['session_id'], initial['run_id']), self.owner)
            sources = client.get(self.home).raise_for_status().json()['runs'][0]['sources']
            cameras = [{k: v for k, v in source.items() if k not in ('available', 'tracked')} for source in sources]
            self.assertEqual(initial['sources'], cameras)
            self.assertEqual([c['id'] for c in cameras], [self.a, self.b])
            self.assertCountEqual([(r['id'], r['kind']) for r in initial['results']],
                                  [('live', 'live'), (self.a, 'recording'), (self.b, 'recording')])
            self.assertEqual(initial['adopted'], 'live')
            laps = self.live_laps(client)
            self.assertEqual(client.get(self.wrong + '/results').status_code, 404)
            version = initial['version']
            self.assertIs(type(version), int)
            self.assertEqual(client.put(url, json=dict(adopted=self.shared, version=version)).status_code, 404)
            self.assertEqual(client.get(url).json(), initial)
            client.get('/api/videos/' + self.b + '/results').raise_for_status()
            adopted = client.put(url, json=dict(adopted=self.b, version=version)).raise_for_status().json()
            self.assertEqual(adopted['sources'], cameras)
            self.assertEqual(client.put(url, json=dict(adopted=self.a, version=version)).status_code, 409)

        self.media.rename(self.root / 'disconnected')
        with self.desktop() as client:
            selected = client.get(url).raise_for_status().json()
            self.assertEqual(selected['adopted'], self.b)
            self.assertEqual(selected['sources'], cameras)
            self.assertEqual(self.recording(client, self.run, selected['adopted'])[0], 'Side')
            self.assertEqual(self.live_laps(client), laps)
            self.assertEqual(client.get(self.other + '/results').json()['adopted'], self.shared)
            restore = self.trash(client)
            self.assertEqual(client.get(url).status_code, 404)
            client.post(restore).raise_for_status()
            self.assertEqual(client.get(url).json()['adopted'], self.b)

    def test_missing_adopted_camera_requires_review_even_without_any_tracking_files(self):
        url = self.run + '/results'
        with self.desktop() as client:
            initial = client.get(url).raise_for_status().json()
            client.put(url, json=dict(adopted=self.a, version=initial['version'])).raise_for_status()
        for link in (self.a, self.b):
            (self.tracks.parent.parent / link / 'tracks.json').unlink()
        with self.desktop() as client:
            result = client.get(url).raise_for_status().json()
            self.assertEqual((result['publication'], result['adopted']), ('review', None))
            board = client.get(self.home + '/standings').raise_for_status().json()
            self.assertEqual((board['entries'], board['pending']), ([], [self.owner[1]]))
            run, = client.get(self.home).raise_for_status().json()['runs']
            self.assertTrue(run['timing'])
            self.assertFalse(any(source['tracked'] for source in run['sources']))
            self.assertTrue(run.get('has_choice'))
            self.assertTrue(result['has_choice'])
            client.put(url, json=dict(adopted='live', version=result['version'])).raise_for_status()
            restored = client.get(self.home + '/standings').raise_for_status().json()
            self.assertEqual([row['laps'][0]['duration'] for row in restored['entries']], [3, 4])

    def test_reanalysis_requires_review_and_invalidates_a_pending_adoption(self):
        url = self.run + '/results'
        with self.desktop() as client:
            initial = client.get(url).raise_for_status().json()
            client.put(url, json=dict(adopted=self.a, version=initial['version'])).raise_for_status()
            selected = client.get(url).raise_for_status().json()
            self.assertEqual(selected['adopted'], self.a)
            # Simulate publication of another analysis without changing the Run or link.
            raw = json.loads(self.tracks.read_text(encoding='utf-8'))
            raw['cars'].insert(0, dict(raw['cars'][0], id=42, name='New track'))
            self.store.atomic_json(self.tracks, raw)
            self.assertEqual(client.put(url, json=dict(adopted=self.a, version=selected['version'])).status_code, 409)

        with self.desktop() as client:
            changed = client.get(url).raise_for_status().json()
            self.assertIsNone(changed['adopted'])
            self.assertEqual(changed['publication'], 'review')
            self.assertNotEqual(changed['version'], selected['version'])
            self.live_laps(client)
            client.put(url, json=dict(adopted='live', version=changed['version'])).raise_for_status()
            self.assertEqual(client.get(url).json()['adopted'], 'live')

    def test_alias_is_separate_from_the_adopted_measurement_and_its_track_file(self):
        url = self.run + '/results'
        editor = '/api/videos/' + self.a
        original = self.tracks.read_bytes()
        with self.desktop() as client:
            report = client.get(editor + '/results').raise_for_status()
            car, = report.json()['cars']
            headers = {'X-RC-Tracks': report.headers['X-RC-Tracks']}
            version = client.get(url).json()['version']
            client.put(url, json=dict(adopted=self.a, version=version)).raise_for_status()
            rename = editor + '/cars/' + str(car['id'])
            client.patch(rename, headers=headers, json={'name': 'Blue'}).raise_for_status()
            self.assertEqual(client.patch(rename, headers=headers, json={'name': 'Stale'}).status_code, 409)
        with self.desktop() as client:
            self.assertEqual(client.get(url).json()['adopted'], self.a)
            self.assertEqual(self.tracks.read_bytes(), original)
            self.assertEqual(self.recording(client, self.run, self.a), ('Blue', car['laps']))
            self.store.atomic_json(self.tracks, json.loads(original))
            self.assertEqual(client.get(url).json()['publication'], 'review')
            self.assertEqual(self.recording(client, self.run, self.a)[0], 'Front')

    def test_ambiguous_track_ids_cannot_be_published_or_adopted(self):
        raw = json.loads(self.tracks.read_bytes())
        car, = raw['cars']
        missing = dict(car)
        del missing['id']
        url = self.run + '/results'
        source = f'{self.run}/sources/{self.a}'
        with self.desktop() as client:
            for fault, cars in [('duplicate', [car, car]), ('missing', [missing]), ('zero', [dict(car, id=0)])]:
                with self.subTest(fault=fault):
                    self.store.atomic_json(self.tracks, dict(raw, cars=cars))
                    before = client.get(url).raise_for_status().json()
                    for path in [f'/api/videos/{self.a}/results', source + '/summary', source + '/assignments']:
                        self.assertEqual(client.get(path).status_code, 409, path)
                    response = client.put(url, json=dict(adopted=self.a, version=before['version']))
                    self.assertEqual(response.status_code, 409)
                    self.assertEqual(client.get(url).json(), before)
                    self.assertEqual(before['adopted'], 'live')
                    self.live_laps(client)

    def test_damaged_lap_index_is_isolated_and_repaired_offline(self):
        journal = PracticeStore(self.workspace, self.owner[0])
        journal.prepare()
        control, stint, _ = timed_run.admit(journal, None, 12)
        timed_run.finish(journal, control, 'stopped', lap=(stint, 1, 17, 5), leaving=[stint])
        url = self.run + '/results'
        board = self.home + '/standings'
        summary = f'{self.run}/sources/{self.a}/summary'
        with self.desktop() as client:
            version = client.get(url).raise_for_status().json()['version']
            ready = client.put(url, json=dict(adopted=self.a, version=version)).raise_for_status().json()
            saved = client.get(summary).raise_for_status().json()
            standings = client.get(board).raise_for_status().json()
            self.assertEqual(ready['publication'], 'ready')
            self.assertCountEqual([row['run'] for row in standings['entries']], [self.owner[1], control])
        self.media.rename(self.root / 'disconnected')
        with self.catalogue.transaction() as db:
            row = db.execute('SELECT laps FROM measurements WHERE source=?', (self.a,)).fetchone()
            facts = json.loads(row[0])
        car, = facts['cars']
        faults = {
            'truncated': '{',
            'missing': '{}',
            'duplicate': json.dumps(dict(facts, cars=[car, car])),
            'malformed lap': json.dumps(dict(facts, cars=[dict(car, laps=[{}])])),
        }
        for fault, value in faults.items():
            with self.subTest(fault=fault), self.desktop() as client:
                with self.catalogue.transaction(write=True) as db:
                    db.execute('UPDATE measurements SET laps=? WHERE source=?', (value, self.a))
                pending = client.get(url).raise_for_status().json()
                self.assertEqual((pending['adopted'], pending['publication']), (self.a, 'pending'))
                partial = client.get(board).raise_for_status().json()
                self.assertEqual(partial['pending'], [self.owner[1]])
                self.assertEqual(partial['entries'], [row for row in standings['entries'] if row['run'] == control])
                self.assertEqual(client.get(summary).raise_for_status().json(), saved)
                self.assertEqual(client.get(url).raise_for_status().json(), ready)
                self.assertEqual(client.get(board).raise_for_status().json(), standings)

    def test_index_cannot_relabel_a_generation_or_borrow_another_links_laps(self):
        source = f'{self.other}/sources/{self.shared}'
        with self.desktop() as client:
            for link in (self.a, self.shared):
                client.get(f'/api/videos/{link}/results').raise_for_status()
            expected = client.get(source + '/summary').raise_for_status().json()
            for update in ["analysis='wrong'", "setup=NULL", "analysis=x'01'", "setup=x'01'",
                           "analysis=CAST(x'FF' AS TEXT)",
                           f"(laps,checksum)=(SELECT laps,checksum FROM measurements WHERE source='{self.a}')"]:
                with self.subTest(update=update), self.catalogue.transaction(write=True) as db:
                    db.execute(f'UPDATE measurements SET {update} WHERE source=?', (self.shared,))
                state = client.get(self.other + '/results').raise_for_status().json()
                self.assertEqual(state['publication'], 'pending')
                self.assertEqual(client.get(source + '/summary').raise_for_status().json(), expected)

    def test_unreadable_recording_cannot_replace_the_current_result(self):
        self.media.rename(self.root / 'disconnected')
        url = self.run + '/results'
        with self.desktop() as client:
            before = client.get(url).raise_for_status().json()
            response = client.put(url, json=dict(adopted=self.b, version=before['version']))
            self.assertEqual(response.status_code, 409)
            self.assertEqual(client.get(url).json(), before)

    def test_standings_follow_adoption_and_vehicle_corrections_without_counting_live_twice(self):
        url = self.run + '/results'
        standings = self.home + '/standings'
        with self.desktop() as client:
            initial = client.get(standings).raise_for_status().json()
            self.assertEqual([r['laps'][0]['duration'] for r in initial['entries']], [3, 4])
            version = client.get(url).json()['version']
            client.put(url, json=dict(adopted=self.b, version=version)).raise_for_status()
            name, measured = self.recording(client, self.run, self.b)
            self.assertEqual(name, 'Side')
            assignments = f'{self.run}/sources/{self.b}/assignments'
            source = client.get(assignments).raise_for_status().json()
            target = initial['entries'][0]['vehicle_id']
            body = dict(tracks_version=source['tracks_version'],
                        changes=[dict(track=source['tracks'][0]['id'], revision=0, vehicle=target)])
            client.patch(assignments, json=body).raise_for_status()
        self.media.rename(self.root / 'disconnected')
        with self.desktop() as client:
            with patch.object(result_service, 'analyse', side_effect=AssertionError('Recomputed standings')):
                board = client.get(standings).raise_for_status().json()
            row, = board['entries']
            self.assertEqual(board['pending'], [])
            self.assertEqual((row['link'], row['vehicle_id']), (self.b, target))
            self.assertEqual([lap['duration'] for lap in row['laps']], [l['lap_time'] for l in measured])
            self.live_laps(client)
            restore = self.trash(client)
            self.assertEqual(client.get(standings).json()['entries'], [])
            client.post(restore).raise_for_status()
            self.assertEqual(client.get(standings).json(), board)
            side = self.tracks.parent.parent / self.b / 'tracks.json'
            self.store.atomic_json(side, json.loads(side.read_bytes()))
            stale = client.get(standings).raise_for_status().json()
            self.assertEqual(stale['entries'], [])
            self.assertEqual(stale['pending'], [self.owner[1]])

    def test_cold_pinned_preview_measures_once_and_caches_the_prepared_geometry(self):
        with self.desktop() as client:
            index = client.get(self.run + '/results').raise_for_status().json()
            item = next(r for r in index['results'] if r['id'] == self.a)
            tracks, setup = item['revision'].split('.')
            headers = {'X-RC-Tracks': tracks, 'X-RC-Setup': setup}
            url = f'{self.run}/sources/{self.a}/report'
            with patch.object(result_service, 'analyse', wraps=result_service.analyse) as measure:
                first = client.get(url, headers=headers).raise_for_status()
                self.assertEqual(measure.call_count, 1)
                self.media.rename(self.root / 'disconnected')
                self.assertEqual(client.get(url, headers=headers).raise_for_status().content, first.content)
                self.assertEqual(measure.call_count, 1)

    def test_busy_writer_defers_publication_and_a_cache_hit_repairs_it_once(self):
        report = f'/api/videos/{self.shared}/results'
        board = self.other.split('/runs/')[0] + '/standings'
        results = self.other + '/results'
        with self.desktop() as client, patch.object(result_service, 'analyse', wraps=result_service.analyse) as measure:
            writer = sqlite3.connect(self.catalogue.path)
            try:
                writer.execute('BEGIN IMMEDIATE')
                first = client.get(report).raise_for_status()
                pending = client.get(results).raise_for_status().json()
                self.assertEqual(pending['publication'], 'pending')
                self.assertEqual(client.get(board).json()['pending'], [pending['run_id']])
            finally:
                writer.close()
            self.assertEqual(client.get(report).raise_for_status().content, first.content)
            self.assertEqual(client.get(results).json()['publication'], 'ready')
            self.assertEqual(client.get(report).raise_for_status().content, first.content)
            self.assertEqual(measure.call_count, 1)
        self.media.rename(self.root / 'disconnected')
        with self.desktop() as client:
            saved = client.get(board).raise_for_status().json()
            self.assertEqual(saved['pending'], [])
            row, = saved['entries']
            self.assertEqual([lap['duration'] for lap in row['laps']],
                             [lap['lap_time'] for lap in first.json()['cars'][0]['laps']])

    def test_pinned_offline_read_recovers_after_process_loss_during_publication(self):
        results = self.other + '/results'
        board = self.other.split('/runs/')[0] + '/standings'
        with self.desktop() as client:
            writer = sqlite3.connect(self.catalogue.path)
            try:
                writer.execute('BEGIN IMMEDIATE')
                client.get(f'/api/videos/{self.shared}/results').raise_for_status()
            finally:
                writer.close()
        self.media.rename(self.root / 'disconnected')
        with self.desktop() as client:
            state = client.get(results).raise_for_status().json()
            self.assertEqual(state['publication'], 'pending')
            tracks, setup = state['results'][0]['revision'].split('.')
            client.get(f'{self.other}/sources/{self.shared}/report',
                       headers={'X-RC-Tracks': tracks, 'X-RC-Setup': setup}).raise_for_status()
            self.assertEqual(client.get(results).json()['publication'], 'ready')
            row, = client.get(board).raise_for_status().json()['entries']
            self.assertEqual(len(row['laps']), 2)

    def test_damaged_alias_is_local_to_one_run_and_does_not_erase_laps(self):
        with self.desktop() as client:
            editor = f'/api/videos/{self.a}'
            report = client.get(editor + '/results').raise_for_status()
            url = self.run + '/results'
            initial = client.get(url).json()
            client.put(url, json=dict(adopted=self.a, version=initial['version'])).raise_for_status()
            alias = self.tracks.parent / ('names-' + report.headers['X-RC-Tracks'] + '.json')
            for value in [b'[]', b'{', b'{"7": 4}']:
                alias.write_bytes(value)
                board = client.get(self.home + '/standings').raise_for_status().json()
                self.assertEqual(board['damaged_names'], [self.owner[1]])
                row, = board['entries']
                self.assertEqual((row['name'], len(row['laps'])), ('Front', 2))
                self.assertEqual(client.get(url).json()['publication'], 'ready')
                self.assertEqual(client.get(editor + '/results').raise_for_status().json()['cars'][0]['name'], 'Front')
            alias.write_text('{"7":"Blue"}')
            board = client.get(self.home + '/standings').raise_for_status().json()
            self.assertEqual(board['damaged_names'], [])
            self.assertEqual(board['entries'][0]['name'], 'Blue')

    def test_rebuilding_after_rename_keeps_original_names_in_the_timing_index(self):
        editor = f'/api/videos/{self.shared}'
        board = self.other.split('/runs/')[0] + '/standings'
        with self.desktop() as client:
            report = client.get(editor + '/results').raise_for_status()
            original = report.headers['X-RC-Tracks']
            client.patch(editor + '/cars/7', json=dict(name='Blue'),
                         headers={'X-RC-Tracks': original}).raise_for_status()
            setup = dict(report.json()['calibration'], finish=[[160, 110], [160, 165]])
            client.put(editor + '/calibration', json=setup,
                       headers={'X-RC-Setup': report.headers['X-RC-Setup']}).raise_for_status()
            client.get(editor + '/results').raise_for_status()
            self.assertEqual(client.get(board).json()['entries'][0]['name'], 'Blue')
            alias = self.tracks.parent.parent / self.shared / f'names-{original}.json'
            alias.write_text('[]')
            self.assertEqual(client.get(board).json()['entries'][0]['name'], 'Evening')
            alias.unlink()
            self.assertEqual(client.get(board).json()['entries'][0]['name'], 'Evening')

    def test_published_candidates_and_session_totals_do_not_open_sample_files(self):
        with self.desktop() as client:
            for link in (self.a, self.b):
                client.get('/api/videos/' + link + '/results').raise_for_status()
            url = self.run + '/results'
            version = client.get(url).json()['version']
            client.put(url, json=dict(adopted=self.a, version=version)).raise_for_status()
            original = Path.open

            def check(path, *args, **kwargs):
                self.assertNotEqual(path.name, 'tracks.json')
                return original(path, *args, **kwargs)

            with patch.object(Path, 'open', check):
                self.assertEqual(client.get(url).raise_for_status().json()['adopted'], self.a)
                row, = client.get(self.home + '/standings').raise_for_status().json()['entries']
                self.assertEqual(len(row['laps']), 2)

    def test_implicit_selection_counts_results_not_attached_cameras(self):
        url = self.other + '/results'
        with self.desktop() as client:
            tracks = self.store.artifact('local', self.shared, 'tracks.json')
            raw = json.loads(tracks.read_text(encoding='utf-8'))
            tracks.unlink()
            empty = client.get(url).raise_for_status().json()
            self.assertIsNone(empty['adopted'])
            self.assertEqual(empty['results'], [])

            body = dict(asset_id=self.store.asset_id('Second.avi'), version=self.other_version)
            session = client.post(self.other + '/sources', json=body).raise_for_status().json()
            link = session['runs'][0]['sources'][1]['id']
            self.store.atomic_json(tracks, raw)
            self.assertEqual(client.get(url).json()['adopted'], self.shared)
            raw['video']['id'] = link
            self.store.atomic_json(self.store.artifact('local', link, 'tracks.json'), raw)
            ambiguous = client.get(url).raise_for_status().json()
            self.assertCountEqual([r['id'] for r in ambiguous['results']], [self.shared, link])
            self.assertIsNone(ambiguous['adopted'])

    def test_summary_includes_identity_and_only_the_selected_lap_loads_samples(self):
        base = f'{self.run}/sources/{self.a}'
        with self.desktop() as client:
            before = client.get(self.run + '/results').json()
            version = next(c['revision'] for c in before['results'] if c['id'] == self.a)
            tracks, setup = version.split('.')
            pins = {'X-RC-Tracks': tracks, 'X-RC-Setup': setup}
            first = client.get(base + '/summary', headers=pins).raise_for_status()
            self.assertNotIn(b'"samples"', first.content)
            self.assertEqual(first.json()['assigned'], {})
            link = client.get(base + '/assignments').raise_for_status().json()
            track, = link['tracks']
            body = dict(tracks_version=tracks, new_name='Silver',
                        changes=[dict(track=track['id'], revision=0, vehicle=None)])
            client.patch(base + '/assignments', json=body).raise_for_status()
            with patch.object(result_service, 'analyse', side_effect=AssertionError('Recomputed timing')):
                summary = client.get(base + '/summary', headers=pins).raise_for_status().json()
                self.assertEqual(summary['assigned'][str(track['id'])]['name'], 'Silver')
                car, = summary['cars']
                self.assertEqual(len(car['laps']), 2)
                lap = car['laps'][0]
                path = base + f"/laps/{track['id']}/{lap['number']}"
                response = client.get(path, headers=pins).raise_for_status()
                samples = response.json()['samples']
                self.assertTrue(samples)
                self.assertTrue(all(lap['start'] <= r['frame'] / summary['fps'] <= lap['end'] for r in samples))
                self.assertEqual(client.get(path).status_code, 409)
                self.assertEqual(client.get(path + '0', headers=pins).status_code, 404)
                self.assertEqual(client.get(path.replace(self.run, self.other), headers=pins).status_code, 404)
                self.assertEqual(client.get(self.run + '/results').json()['adopted'], 'live')
            self.store.atomic_json(self.tracks, json.loads(self.tracks.read_bytes()))
            for endpoint in [base + '/summary', path]:
                self.assertEqual(client.get(endpoint, headers=pins).status_code, 409)

    def test_changed_finish_only_invalidates_the_adopted_camera_it_belongs_to(self):
        url = self.run + '/results'
        with self.desktop() as client:
            initial = client.get(url).raise_for_status().json()
            client.put(url, json=dict(adopted=self.a, version=initial['version'])).raise_for_status()
            for link in (self.b, self.a):
                editor = '/api/videos/' + link
                info = client.get(editor).raise_for_status()
                body = dict(info.json()['calibration'], finish=[[160, 110], [160, 165]])
                client.put(editor + '/calibration', json=body,
                           headers={'X-RC-Setup': info.headers['X-RC-Setup']}).raise_for_status()
                state = client.get(url).raise_for_status().json()
                self.assertEqual(state['adopted'], self.a if link == self.b else None)
                self.assertEqual(state['publication'], 'review' if link == self.a else 'ready')
            self.assertEqual(client.get(self.other + '/results').json()['adopted'], self.shared)
