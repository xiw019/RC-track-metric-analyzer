"""One outing can have live timing and several analyses of the same driving."""

import json
import sqlite3
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from browser_fixture import seed
from mixed_run_fixture import seed_mixed
from run_fixture import publish_tracks, save_setup, saved_source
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
        self.shared = other.runs[0].sources[0].id
        self.owner = (session.id, run)
        self.home = '/api/activities/' + session.id
        self.run = self.home + '/runs/' + run
        self.other = f'/api/activities/{other.id}/runs/{other.runs[0].id}'
        self.wrong = f'/api/activities/{other.id}/runs/{run}'
        self.practice = f'/api/practice/{session.id}'
        self.live = self.run + '/metrics?source=live'
        self.library = self.practice + '/identities'

    def desktop(self):
        with patch.dict('os.environ', RC_STUDIO_DATA=str(self.root)):
            app = create_api(serve_frontend=False)
        return TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000))

    def samples(self, link):
        source = saved_source(self.store, 'local', link)
        return source.tracks_file(source.analysis().id)

    def rerun(self, link, **changes):
        """Publish another analysis of the same samples without changing the Run or link."""
        raw = json.loads(self.samples(link).read_bytes())
        return publish_tracks(self.store, 'local', link, dict(raw, **changes))

    def move_camera(self, link):
        # New calibration points need a new frame alignment, which only a report read prepares.
        cal = saved_source(self.store, 'local', link).setup().calibration
        points = [(x, y + 2) for x, y in cal.points]
        save_setup(self.store, 'local', link, calibration=cal.model_copy(update=dict(points=points)))

    def forget_laps(self, link, value='NULL', *, rows=True):
        with self.catalogue.transaction(write=True) as db:
            if rows:
                db.execute('DELETE FROM lap WHERE analysis=(SELECT id FROM analysis WHERE source=?)', (link,))
            db.execute(f'UPDATE analysis SET laps_setup={value} WHERE source=?', (link,))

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

    def test_missing_adopted_camera_requires_review_even_without_any_analysis(self):
        url = self.run + '/results'
        with self.desktop() as client:
            initial = client.get(url).raise_for_status().json()
            client.put(url, json=dict(adopted=self.a, version=initial['version'])).raise_for_status()
        # No route removes an analysis without replacing it. Model a catalogue that lost both rows.
        with self.catalogue.transaction(write=True) as db:
            db.execute('DELETE FROM analysis WHERE source IN (?,?)', (self.a, self.b))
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
            car, = json.loads(self.samples(self.a).read_bytes())['cars']
            self.rerun(self.a, cars=[dict(car, id=42, name='New track'), car])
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
        samples = self.samples(self.a)
        original = samples.read_bytes()
        with self.desktop() as client:
            report = client.get(editor + '/results').raise_for_status()
            car, = report.json()['cars']
            headers = {'X-RC-Tracks': report.headers['X-RC-Tracks']}
            version = client.get(url).json()['version']
            client.put(url, json=dict(adopted=self.a, version=version)).raise_for_status()
            rename = editor + '/cars/' + str(car['id'])
            renamed = client.patch(rename, headers=headers, json={'name': 'Blue'}).raise_for_status()
            self.assertEqual(renamed.headers['X-RC-Tracks'], headers['X-RC-Tracks'] + ':1')
            self.assertEqual(client.patch(rename, headers=headers, json={'name': 'Stale'}).status_code, 409)
        with self.desktop() as client:
            self.assertEqual(client.get(url).json()['adopted'], self.a)
            self.assertEqual(samples.read_bytes(), original)
            self.assertEqual(self.recording(client, self.run, self.a), ('Blue', car['laps']))
            row, = client.get(self.home + '/standings').raise_for_status().json()['entries']
            self.assertEqual((row['name'], len(row['laps'])), ('Blue', 2))
            # A new analysis of the same samples starts from its own names and needs a new choice.
            self.rerun(self.a)
            self.assertFalse(samples.exists())
            self.assertEqual(client.get(url).json()['publication'], 'review')
            self.assertEqual(self.recording(client, self.run, self.a)[0], 'Front')

    def test_ambiguous_track_ids_cannot_be_published_or_adopted(self):
        samples = self.samples(self.a)
        original = samples.read_bytes()
        raw = json.loads(original)
        car, = raw['cars']
        missing = dict(car)
        del missing['id']
        url = self.run + '/results'
        source = f'{self.run}/sources/{self.a}'
        faults = [('duplicate', [car, car]), ('missing', [missing]), ('zero', [dict(car, id=0)])]
        with self.desktop() as client:
            before = client.get(url).raise_for_status().json()
            self.assertEqual(before['adopted'], 'live')
            saved = [client.get(path).raise_for_status().json() for path in (f'{self.run}/metrics?source={self.a}', source + '/report')]
            for fault, cars in faults:
                with self.subTest(fault=fault):
                    with self.assertRaises(HTTPException) as refused:
                        publish_tracks(self.store, 'local', self.a, dict(raw, cars=cars))
                    self.assertEqual(refused.exception.status_code, 409)
                    # The refused analysis leaves the previous one current and no file behind.
                    self.assertEqual(list(samples.parent.glob('tracks-*.json')), [samples])
                    self.assertEqual(samples.read_bytes(), original)
                    self.assertEqual(client.get(url).json(), before)
                    self.assertEqual([client.get(path).raise_for_status().json()
                                      for path in (f'{self.run}/metrics?source={self.a}', source + '/report')], saved)
            for fault, cars in faults:
                # The committed samples file is never rewritten. If it is damaged anyway, no report serves it.
                with self.subTest(damaged=fault):
                    samples.write_text(json.dumps(dict(raw, cars=cars)), encoding='utf-8')
                    for path in [f'/api/videos/{self.a}/results', source + '/report']:
                        self.assertEqual(client.get(path).status_code, 409, path)
                    self.assertEqual(client.get(url).json(), before)
                    self.live_laps(client)

    def test_unmeasured_laps_are_isolated_and_repaired_offline(self):
        journal = PracticeStore(self.workspace, self.owner[0])
        journal.prepare()
        control, stint, _ = timed_run.admit(journal, None, 12)
        timed_run.finish(journal, control, 'stopped', lap=(stint, 1, 17, 5), leaving=[stint])
        url = self.run + '/results'
        board = self.home + '/standings'
        metrics = f'{self.run}/metrics?source={self.a}'
        with self.desktop() as client:
            version = client.get(url).raise_for_status().json()['version']
            ready = client.put(url, json=dict(adopted=self.a, version=version)).raise_for_status().json()
            saved = client.get(metrics).raise_for_status().json()
            standings = client.get(board).raise_for_status().json()
            self.assertEqual(ready['publication'], 'ready')
            self.assertCountEqual([row['run'] for row in standings['entries']], [self.owner[1], control])
        self.media.rename(self.root / 'disconnected')
        # Laps count only when they were measured with the current setup revision.
        for fault, rows in [('NULL', True), ('NULL', False), ('laps_setup-1', False), ('laps_setup+1', True)]:
            with self.subTest(fault=fault, rows=rows), self.desktop() as client:
                self.forget_laps(self.a, fault, rows=rows)
                pending = client.get(url).raise_for_status().json()
                self.assertEqual((pending['adopted'], pending['publication']), (self.a, 'pending'))
                partial = client.get(board).raise_for_status().json()
                self.assertEqual(partial['pending'], [self.owner[1]])
                self.assertEqual(partial['entries'], [row for row in standings['entries'] if row['run'] == control])
                self.assertEqual(client.get(metrics).raise_for_status().json(), saved)
                self.assertEqual(client.get(url).raise_for_status().json(), ready)
                self.assertEqual(client.get(board).raise_for_status().json(), standings)

    def test_laps_of_another_setup_revision_are_never_served(self):
        metrics = f'{self.other}/metrics?source={self.shared}'
        with self.desktop() as client:
            expected = client.get(metrics).raise_for_status().json()
            for value in ["NULL", "laps_setup+1", "'wrong'", "x'01'"]:
                with self.subTest(laps_setup=value):
                    self.forget_laps(self.shared, value, rows=False)
                    state = client.get(self.other + '/results').raise_for_status().json()
                    self.assertEqual(state['publication'], 'pending')
                    self.assertEqual(client.get(metrics).raise_for_status().json(), expected)
                    self.assertEqual(client.get(self.other + '/results').json()['publication'], 'ready')

    def test_unreadable_recording_cannot_replace_the_current_result(self):
        url = self.run + '/results'
        self.move_camera(self.b)
        self.media.rename(self.root / 'disconnected')
        with self.desktop() as client:
            before = client.get(url).raise_for_status().json()
            self.assertEqual({r['id']: r['published'] for r in before['results']},
                             {'live': True, self.a: True, self.b: False})
            response = client.put(url, json=dict(adopted=self.b, version=before['version']))
            self.assertEqual(response.status_code, 409)
            self.assertEqual(client.get(url).json(), before)
            # The camera that was measured while its video was connected needs no media.
            adopted = client.put(url, json=dict(adopted=self.a, version=before['version'])).raise_for_status().json()
            self.assertEqual((adopted['adopted'], adopted['publication']), (self.a, 'ready'))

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
            self.rerun(self.b)
            stale = client.get(standings).raise_for_status().json()
            self.assertEqual(stale['entries'], [])
            self.assertEqual(stale['pending'], [self.owner[1]])

    def test_cold_pinned_preview_prepares_the_geometry_once_and_reads_it_offline(self):
        self.move_camera(self.a)
        with self.desktop() as client:
            index = client.get(self.run + '/results').raise_for_status().json()
            item = next(r for r in index['results'] if r['id'] == self.a)
            self.assertFalse(item['published'])
            tracks, setup = item['revision'].split('.')
            headers = {'X-RC-Tracks': tracks, 'X-RC-Setup': setup}
            url = f'{self.run}/sources/{self.a}/report'
            with patch.object(result_service, '_plane', wraps=result_service._plane) as align:
                self.assertEqual(client.get(url).status_code, 409)
                self.assertEqual(align.call_count, 0)
                first = client.get(url, headers=headers).raise_for_status()
                self.assertEqual(align.call_count, 1)
                self.assertEqual(client.get(url, headers=headers).raise_for_status().content, first.content)
                self.media.rename(self.root / 'disconnected')
                self.assertEqual(client.get(url, headers=headers).raise_for_status().content, first.content)
                self.assertEqual(client.get(url).raise_for_status().content, first.content)
                self.assertEqual(align.call_count, 1)
            ready = client.get(self.run + '/results').raise_for_status().json()
            self.assertTrue(next(r for r in ready['results'] if r['id'] == self.a)['published'])
            # Publishing the prepared laps does not invalidate the preview that prepared them.
            self.assertEqual(ready['version'], index['version'])

    def test_busy_writer_defers_publication_and_the_next_read_repairs_it(self):
        report = f'/api/videos/{self.shared}/results'
        board = self.other.split('/runs/')[0] + '/standings'
        results = self.other + '/results'
        self.move_camera(self.shared)
        with self.desktop() as client:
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
        self.move_camera(self.shared)
        with self.desktop() as client:
            writer = sqlite3.connect(self.catalogue.path)
            try:
                writer.execute('BEGIN IMMEDIATE')
                # The report prepares its geometry, but the process ends before the laps commit.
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



    def test_remeasuring_after_rename_keeps_the_alias_and_the_original_name(self):
        editor = f'/api/videos/{self.shared}'
        board = self.other.split('/runs/')[0] + '/standings'
        samples = self.samples(self.shared)
        original = samples.read_bytes()
        with self.desktop() as client:
            report = client.get(editor + '/results').raise_for_status()
            client.patch(editor + '/cars/7', json=dict(name='Blue'),
                         headers={'X-RC-Tracks': report.headers['X-RC-Tracks']}).raise_for_status()
            before = client.get(board).raise_for_status().json()
            setup = dict(report.json()['calibration'], finish=[[160, 110], [160, 165]])
            client.put(editor + '/calibration', json=setup,
                       headers={'X-RC-Setup': report.headers['X-RC-Setup']}).raise_for_status()
            # A moved finish line keeps the camera fit, so the laps follow the setup without a report read.
            after = client.get(board).raise_for_status().json()
            self.assertEqual(after['pending'], [])
            self.assertEqual(after['entries'][0]['name'], 'Blue')
            self.assertNotEqual(after['entries'][0]['laps'], before['entries'][0]['laps'])
            self.assertEqual(client.get(editor + '/results').raise_for_status().json()['cars'][0]['name'], 'Blue')
            self.assertEqual(samples.read_bytes(), original)
            with self.catalogue.transaction() as db:
                names = db.execute("""SELECT t.name, t.alias FROM analysis_track t JOIN analysis a ON a.id=t.analysis
                    WHERE a.source=?""", (self.shared,)).fetchall()
            self.assertEqual([tuple(row) for row in names], [('Evening', 'Blue')])

    def test_published_candidates_and_session_totals_do_not_open_sample_files(self):
        with self.desktop() as client:
            url = self.run + '/results'
            version = client.get(url).json()['version']
            # No report was read. Laps measured at publication are enough to adopt a camera.
            client.put(url, json=dict(adopted=self.a, version=version)).raise_for_status()
            opened = []

            def check(original):
                def read(path, *args, **kwargs):
                    if path.name.startswith('tracks-'):
                        opened.append(path)
                    return original(path, *args, **kwargs)
                return read

            with patch.object(Path, 'open', check(Path.open)), \
                    patch.object(Path, 'read_bytes', check(Path.read_bytes)), \
                    patch.object(Path, 'read_text', check(Path.read_text)):
                self.assertEqual(client.get(url).raise_for_status().json()['adopted'], self.a)
                row, = client.get(self.home + '/standings').raise_for_status().json()['entries']
                self.assertEqual(len(row['laps']), 2)
                self.assertEqual(opened, [])
                # The probe does see a report read.
                client.get(f'{self.run}/sources/{self.a}/report').raise_for_status()
                self.assertTrue(opened)
            for link in (self.a, self.b):
                self.samples(link).unlink()
            self.assertEqual(client.get(url).raise_for_status().json()['adopted'], self.a)
            self.assertEqual(client.get(self.home + '/standings').raise_for_status().json()['entries'], [row])
            self.assertEqual(client.get(f'{self.run}/sources/{self.a}/report').status_code, 409)

    def test_implicit_selection_counts_results_not_attached_cameras(self):
        raw = json.loads(self.samples(self.shared).read_bytes())
        session, version = self.workspace.import_session('Night', self.workspace.catalogue.get(self.owner[0])[0].date,
                                                         self.store.asset_id('Oval.avi'))
        run = session.runs[0]
        first = run.sources[0].id
        base = f'/api/activities/{session.id}'
        url = f'{base}/runs/{run.id}/results'
        with self.desktop() as client:
            empty = client.get(url).raise_for_status().json()
            self.assertIsNone(empty['adopted'])
            self.assertEqual((empty['results'], empty['publication']), ([], 'empty'))

            body = dict(asset_id=self.store.asset_id('Second.avi'), version=version)
            session = client.post(f'{base}/runs/{run.id}/sources', json=body).raise_for_status().json()
            link = session['runs'][0]['sources'][1]['id']
            publish_tracks(self.store, 'local', first, dict(raw, video=dict(raw['video'], id=first)))
            single = client.get(url).raise_for_status().json()
            # An uncalibrated source has nothing to prepare. It is ready without a report read.
            self.assertEqual((single['adopted'], single['publication']), (first, 'ready'))
            publish_tracks(self.store, 'local', link, dict(raw, video=dict(raw['video'], id=link)))
            ambiguous = client.get(url).raise_for_status().json()
            self.assertCountEqual([r['id'] for r in ambiguous['results']], [first, link])
            self.assertIsNone(ambiguous['adopted'])
            self.assertEqual(ambiguous['publication'], 'review')

    def test_timing_only_source_is_ready_in_standings_without_a_report_or_its_samples(self):
        raw = json.loads(self.samples(self.shared).read_bytes())
        day = self.workspace.catalogue.get(self.owner[0])[0].date
        session, _ = self.workspace.import_session('Night', day, self.store.asset_id('Oval.avi'))
        run = session.runs[0]
        link = run.sources[0].id
        base = f'/api/activities/{session.id}'
        save_setup(self.store, 'local', link, timing=dict(finish=[[160, 10], [160, 60]]))
        publish_tracks(self.store, 'local', link, dict(raw, video=dict(raw['video'], id=link)))
        self.samples(link).unlink()
        self.media.rename(self.root / 'disconnected')
        with self.desktop() as client, \
                patch.object(result_service, 'analyse', side_effect=AssertionError('Recomputed standings')):
            state = client.get(f'{base}/runs/{run.id}/results').raise_for_status().json()
            self.assertEqual((state['adopted'], state['publication']), (link, 'ready'))
            board = client.get(base + '/standings').raise_for_status().json()
            self.assertEqual(board['pending'], [])
            row, = board['entries']
            self.assertEqual((row['run'], row['link'], row['name'], row['review']), (run.id, link, 'Evening', True))
            self.assertEqual(len(row['laps']), 2)
            self.assertTrue(all(lap['duration'] > 0 and lap['end'] > lap['start'] for lap in row['laps']))

    def test_metrics_include_identity_and_only_the_selected_lap_loads_samples(self):
        base = f'{self.run}/sources/{self.a}'
        metrics = f'{self.run}/metrics?source={self.a}'
        with self.desktop() as client:
            before = client.get(self.run + '/results').json()
            version = next(c['revision'] for c in before['results'] if c['id'] == self.a)
            tracks, setup = version.split('.')
            pins = {'X-RC-Tracks': tracks, 'X-RC-Setup': setup}
            first = client.get(metrics, headers=pins).raise_for_status()
            # A lap trace must match the revision that these headers name.
            self.assertEqual({name: first.headers[name] for name in pins}, pins)
            self.assertEqual([car['label'] for car in first.json()['cars']], ['Front'])
            self.assertNotIn('X-RC-Tracks', client.get(self.live).raise_for_status().headers)
            link = client.get(base + '/assignments').raise_for_status().json()
            track, = link['tracks']
            body = dict(tracks_version=tracks, new_name='Silver',
                        changes=[dict(track=track['id'], revision=0, vehicle=None)])
            client.patch(base + '/assignments', json=body).raise_for_status()
            with patch.object(result_service, 'analyse', side_effect=AssertionError('Recomputed timing')):
                saved = client.get(metrics, headers=pins).raise_for_status().json()
                self.assertEqual([car['label'] for car in saved['cars']], ['Silver'])
                self.assertEqual(len(saved['laps']), 2)
                lap = saved['laps'][0]
                path = base + f"/laps/{track['id']}/{lap['number']}"
                trace = client.get(path, headers=pins).raise_for_status().json()
                self.assertEqual((trace['view'], trace['width'], trace['height']), (self.a, 320, 180))
                points = trace['points']
                self.assertTrue(points[0][4])
                self.assertFalse(any(point[4] for point in points[1:]))
                self.assertTrue(0 <= points[0][0] < .05 and lap['duration'] - .05 < points[-1][0] <= lap['duration'])
                self.assertEqual(client.get(path).status_code, 409)
                self.assertEqual(client.get(path.replace(self.run, self.other), headers=pins).status_code, 404)
                self.assertEqual(client.get(self.run + '/results').json()['adopted'], 'live')
            self.assertEqual(client.get(path + '0', headers=pins).status_code, 404)
            self.rerun(self.a)
            for endpoint in [metrics, path]:
                stale = client.get(endpoint, headers=pins)
                self.assertEqual((stale.status_code, stale.headers['X-RC-Conflict']), (409, 'tracks'))

    def test_missing_lap_of_a_published_result_is_not_found_without_measuring_the_report(self):
        base = f'{self.run}/sources/{self.a}'
        with self.desktop() as client:
            pinned = client.get(f'{self.run}/metrics?source={self.a}').raise_for_status()
            pins = {name: pinned.headers[name] for name in ('X-RC-Tracks', 'X-RC-Setup')}
            with patch.object(result_service, 'analyse', side_effect=AssertionError('Recomputed timing')):
                self.assertEqual(client.get(base + '/laps/7/3', headers=pins).status_code, 404)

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
