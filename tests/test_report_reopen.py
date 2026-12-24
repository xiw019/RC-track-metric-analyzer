"""A warm report must honor the same evidence and ownership checks as a cold read."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from browser_fixture import measured_run, seed
from src.core.bird import TrackPlane
from src.web.api import create_api
from src.web.services import result_service
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.recording_store import RecordingStore, ReportSource


class ReportReopenTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        measured_run(root, *seed(root))
        self.store = RecordingStore(root, require_run=True)
        workspace = ActivityWorkspace(self.store, 'local')
        self.catalogue = workspace.catalogue
        (self.session, self.version), = self.catalogue.activities()
        run, = self.session.runs
        link, = run.sources
        self.folder = workspace.home / 'studio' / link.id
        self.video = workspace.home / 'videos' / 'Oval.avi'
        self.editor = f'/api/videos/{link.id}'
        self.online = self.editor + '/results'
        self.saved = f'/api/activities/{self.session.id}/runs/{run.id}/sources/{link.id}/report'
        self.headers = {'X-RC-Session': self.session.id, 'X-RC-Run': run.id, 'X-RC-Source': link.id}
        with patch.dict(os.environ, RC_STUDIO_DATA=str(root)), \
                patch('src.web.api.RecordingStore', return_value=self.store):
            app = create_api(desktop=True, serve_frontend=False)
        self.client = self.enterContext(TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)))

    def read(self, url):
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200, response.text[:200])
        return response.json()['result'] if url == self.saved else response.json()

    def replace_bytes(self, name, old, new):
        path = self.folder / name
        stamp = path.stat()
        before = path.read_bytes()
        after = before.replace(old, new)
        self.assertNotEqual(before, after)
        self.assertEqual(len(before), len(after))
        path.write_bytes(after)
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(path.stat().st_mtime_ns, stamp.st_mtime_ns)

    def test_unchanged_reads_skip_measurement_and_keep_request_headers_separate(self):
        for calibrated in (True, False):
            if not calibrated:
                (self.folder / 'calibration.json').unlink()
            for url in (self.online, self.saved):
                with self.subTest(calibrated=calibrated, url=url):
                    with patch.object(result_service, 'analyse', wraps=result_service.analyse) as cold:
                        first = self.client.get(url)
                    self.assertEqual(first.status_code, 200)
                    if url == self.online:
                        self.assertEqual(cold.call_count, 1)
                    self.assertNotIn('X-RC-Run', first.headers)
                    headers = self.headers if url == self.online else {}
                    with patch.object(result_service, 'analyse', wraps=result_service.analyse) as analyse:
                        second = self.client.get(url, headers=headers)
                    self.assertEqual(second.status_code, 200)
                    self.assertEqual(second.content, first.content)
                    for name, value in headers.items():
                        self.assertEqual(second.headers.get(name), value)
                    self.assertEqual(analyse.call_count, 0)

    def test_report_file_handles_do_not_block_windows_publication_during_measurement(self):
        opened, measured = [], []
        original, analyse = Path.open, result_service.analyse

        def watch(path, *args, **kwargs):
            if path == self.folder / 'tracks.json':
                opened.append(self.store.lock.locked())
            return original(path, *args, **kwargs)

        def measure(*args, **kwargs):
            measured.append(self.store.lock.locked())
            return analyse(*args, **kwargs)

        with patch.object(Path, 'open', watch), patch.object(result_service, 'analyse', measure):
            for url in (self.online, self.saved):
                self.read(url)
                self.read(url)
        self.assertTrue(opened and all(opened))
        self.assertEqual(measured, [False, False])

    def test_temporary_windows_sharing_conflict_retries_only_the_rename(self):
        path = self.folder / 'tracks.json'
        original = path.read_bytes()
        replace = Path.replace
        blocked = PermissionError('Temporary sharing conflict')
        blocked.winerror = 5
        attempts = []

        def commit(staged, target):
            self.assertEqual(path.read_bytes(), original)
            attempts.append(staged.read_bytes())
            if len(attempts) == 1:
                raise blocked
            return replace(staged, target)

        with patch.object(Path, 'replace', commit):
            self.assertEqual(self.client.patch(self.editor + '/cars/7', json={'name': 'Blue'}).status_code, 200)
        self.assertEqual(attempts, [path.read_bytes()] * 2)
        self.assertEqual(self.read(self.online)['cars'][0]['name'], 'Blue')
        with patch.object(Path, 'replace', side_effect=blocked) as denied:
            with self.assertRaises(PermissionError):
                self.store.atomic_json(path, {})
        self.assertEqual(denied.call_count, 4)
        self.assertEqual(path.read_bytes(), attempts[-1])

    def test_rename_and_same_stamp_track_edit_are_visible_in_both_views(self):
        for url in (self.online, self.saved):
            self.assertEqual(self.read(url)['cars'][0]['name'], 'Amber')
        renamed = self.client.patch(self.editor + '/cars/7', json={'name': 'Green'}, headers=self.headers)
        self.assertEqual(renamed.status_code, 200)
        for url in (self.online, self.saved):
            self.assertEqual(self.read(url)['cars'][0]['name'], 'Green')
        self.replace_bytes('tracks.json', b'Green', b'White')
        for url in (self.online, self.saved):
            self.assertEqual(self.read(url)['cars'][0]['name'], 'White')

    def test_finish_line_edit_changes_laps_without_changing_file_stamp(self):
        (self.folder / 'calibration.json').unlink()
        timing = self.folder / 'timing.json'
        RecordingStore.atomic_json(timing, dict(finish=[[160, 10], [160, 60]]))
        for url in (self.online, self.saved):
            self.assertEqual(len(self.read(url)['cars'][0]['laps']), 2)
        self.replace_bytes('timing.json', b'160', b'300')
        for url in (self.online, self.saved):
            self.assertEqual(self.read(url)['cars'][0]['laps'], [])

    def test_edit_during_measurement_cannot_poison_the_next_read(self):
        measure = result_service.analyse
        edited = False

        def rename_while_measuring(*args, **kwargs):
            nonlocal edited
            if not edited:
                self.replace_bytes('tracks.json', b'Amber', b'Green')
                edited = True
            return measure(*args, **kwargs)

        with patch.object(result_service, 'analyse', side_effect=rename_while_measuring):
            response = self.client.get(self.online)
        self.assertTrue(edited)
        self.assertIn(response.status_code, (200, 409))
        self.assertEqual(self.read(self.online)['cars'][0]['name'], 'Green')

    def test_atomic_edit_then_undo_cannot_pin_the_temporary_name(self):
        path = self.folder / 'tracks.json'
        original = path.read_bytes()
        tracks = json.loads(original)
        read = ReportSource.read_tracks

        def temporary_rename(source, *args, **kwargs):
            tracks['cars'][0]['name'] = 'Green'
            RecordingStore.atomic_json(path, tracks)
            try:
                return read(source, *args, **kwargs)
            finally:
                tracks['cars'][0]['name'] = 'Amber'
                RecordingStore.atomic_json(path, tracks)

        with patch.object(ReportSource, 'read_tracks', autospec=True, side_effect=temporary_rename) as load:
            response = self.client.get(self.online)
        self.assertTrue(load.called)
        self.assertIn(response.status_code, (200, 409))
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(self.read(self.online)['cars'][0]['name'], 'Amber')

    def test_new_calibration_requires_new_geometry_and_changes_distance(self):
        original = self.read(self.online)['cars'][0]['stats']['measured_distance']
        self.assertEqual(self.read(self.saved)['calibration']['width'], 6)
        self.replace_bytes('calibration.json', b'"width": 6', b'"width": 7')
        self.assertEqual(self.client.get(self.saved).status_code, 409)
        for url in (self.online, self.saved):
            result = self.read(url)
            self.assertEqual(result['calibration']['width'], 7)
            self.assertGreater(result['cars'][0]['stats']['measured_distance'], original)

    def test_warm_online_read_repairs_missing_preview_and_damaged_saved_geometry(self):
        self.read(self.online)
        self.read(self.saved)
        self.replace_bytes('report-motion.npz', b'PK', b'XX')
        self.assertEqual(self.client.get(self.saved).status_code, 409)
        image = self.read(self.online)['bird']['image']
        self.read(self.saved)
        (self.folder / ('bird-' + image.rsplit('/', 1)[1])).unlink()
        self.assertEqual(self.client.get(image).status_code, 404)
        repaired = self.read(self.online)['bird']['image']
        self.assertEqual(self.client.get(repaired).status_code, 200)

    def test_temporary_render_failure_does_not_hide_a_later_preview(self):
        with patch.object(TrackPlane, 'render', side_effect=OSError('Disk temporarily full')):
            first = self.read(self.online)
        self.assertIn('bird_error', first)
        self.assertNotIn('bird', first)
        result = self.read(self.online)
        self.assertNotIn('bird_error', result)
        self.assertIn('bird', result)

    def test_broken_calibration_is_rejected_until_repaired(self):
        path = self.folder / 'calibration.json'
        original = path.read_bytes()
        for url in (self.online, self.saved):
            self.read(url)
        path.write_bytes(b'{')
        for url in (self.saved, self.online):
            self.assertEqual(self.client.get(url).status_code, 409)
        self.assertEqual(path.read_bytes(), b'{')
        path.write_bytes(original)
        for url in (self.online, self.saved):
            self.assertEqual(len(self.read(url)['cars'][0]['laps']), 2)

    def test_warm_read_rebuilds_a_truncated_alignment_archive(self):
        first = self.read(self.online)
        path = self.folder / 'alignment.npz'
        path.write_bytes(b'PK\x03\x04')
        result = self.read(self.online)
        self.assertGreater(path.stat().st_size, 4)
        self.assertEqual(result['cars'], first['cars'])
        self.assertEqual(self.client.get(result['bird']['image']).status_code, 200)

    def test_reopen_repairs_geometry_replaced_during_serialization(self):
        render = JSONResponse.render

        def damage_after_projection(response, content):
            body = render(response, content)
            (self.folder / 'report-motion.npz').write_bytes(b'damaged')
            return body

        with patch.object(JSONResponse, 'render', damage_after_projection):
            self.read(self.online)
        self.assertEqual(self.client.get(self.saved).status_code, 409)
        self.read(self.online)
        self.assertEqual(len(self.read(self.saved)['cars'][0]['laps']), 2)

    def test_warm_reads_still_check_run_and_media_ownership(self):
        self.read(self.online)
        self.read(self.saved)
        wrong = {**self.headers, 'X-RC-Run': '0' * 24}
        self.assertEqual(self.client.get(self.online, headers=wrong).status_code, 404)
        entry, _ = self.catalogue.move_to_trash(self.session, self.version, 0)
        for url in (self.online, self.saved):
            self.assertEqual(self.client.get(url).status_code, 404)
        self.catalogue.restore(entry)
        self.read(self.online)
        self.video.unlink()
        self.assertEqual(self.client.get(self.online).status_code, 404)
        self.assertEqual(len(self.read(self.saved)['cars'][0]['laps']), 2)
