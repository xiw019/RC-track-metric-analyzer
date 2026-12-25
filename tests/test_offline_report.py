"""A saved Run can outlive its camera file without granting access to the editor."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np

from browser_fixture import measured_run, seed
from run_fixture import publish_tracks, save_setup
from src.auth import UserManager
from src.core.bird import TrackPlane
from src.web.api import create_api
from src.web.services.activity_workspace import ActivityWorkspace
from src.web.services.recording_store import RecordingStore


def report_url(session_id, run_id, link_id):
    return f'/api/activities/{session_id}/runs/{run_id}/sources/{link_id}/report'


class OfflineReportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        measured_run(self.root, *seed(self.root))
        self.store = RecordingStore(self.root)
        self.workspace = ActivityWorkspace(self.store, 'local')
        (self.session, self.version), = self.workspace.catalogue.activities()
        self.run, = self.session.runs
        self.link, = self.run.sources
        self.folder = self.workspace.home / 'studio' / self.link.id
        self.video = self.workspace.home / 'videos' / 'Oval.avi'
        self.editor = f'/api/videos/{self.link.id}'
        self.url = report_url(self.session.id, self.run.id, self.link.id)
        self.client = self.desktop()

    def desktop(self):
        with patch.dict('os.environ', RC_STUDIO_DATA=str(self.root)):
            app = create_api(desktop=True, serve_frontend=False)
        return self.enterContext(TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 5000)))

    def samples(self):
        """The committed, immutable samples file of the current analysis."""
        source = self.store.report_source('local', self.session.id, self.run.id, self.link.id)
        return source.tracks_file(source.analysis().id)

    def setup(self, **documents):
        return save_setup(self.store, 'local', self.link.id, **documents)

    def online(self):
        response = self.client.get(self.editor + '/results')
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        car, = result['cars']
        self.assertEqual(len(car['laps']), 2)
        self.assertGreater(car['stats']['measured_distance'], 0)
        self.assertTrue(any(s['speed'] and s['world'] for s in car['samples']))
        return result

    def files(self):
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.root.rglob('*') if p.is_file()}

    def offline(self, status=200):
        before = self.files()
        with patch('cv2.VideoCapture', side_effect=AssertionError('decoder opened')), \
                patch('src.web.measurements.matrix_for', side_effect=AssertionError('rebuilt calibration')), \
                patch.object(TrackPlane, 'render', side_effect=AssertionError('rendered a preview')), \
                patch.object(RecordingStore, 'listing', side_effect=AssertionError('scanned media')):
            response = self.client.get(self.url)
        self.assertEqual(self.files(), before)
        self.assertEqual(response.status_code, status, response.text)
        if status == 200:
            report = response.json()
            self.assertEqual((report['session_id'], report['run_id']), (self.session.id, self.run.id))
            result = report['result']
            self.assertNotIn('bird', result)
            self.assertFalse(any('bev' in row for car in result['cars'] for row in car['samples']))
            return result

    def test_reopen_without_camera_preserves_measurements_but_not_editor_access(self):
        online = self.online()
        (self.folder / 'alignment.npz').unlink()
        self.video.unlink()
        self.client = self.desktop()
        before = self.files()
        for response in (self.client.get(self.editor), self.client.get(self.editor + '/results'),
                         self.client.patch(self.editor + '/cars/7', json=dict(name='Changed'))):
            self.assertEqual(response.status_code, 404, response.request.url)
        self.assertEqual(self.files(), before)
        saved = self.offline()
        for key, value in dict(online['video'], name=self.video.name).items():
            self.assertEqual(saved['video'][key], value, key)
        for key in ('start_frame', 'end_frame', 'chrono', 'calibration'):
            self.assertEqual(saved[key], online[key], key)
        for row in online['cars'][0]['samples']:
            row.pop('bev', None)
        self.assertEqual(saved['cars'], online['cars'])

    def moving_camera_report(self):
        transforms = np.tile(np.eye(3), (390, 1, 1))
        transforms[:, 0, 2] = np.sin(np.arange(390) / 10)
        ok = np.ones(390, bool)
        ok[64] = False
        # Publication already aligned the fixed fixture. Register this camera again.
        (self.folder / 'alignment.npz').unlink()
        with patch('src.core.bird.align_frames', return_value=(transforms, ok)):
            return self.online()

    def test_moving_camera_keeps_registration_gaps_and_fitted_coordinates(self):
        online = self.moving_camera_report()
        self.video.unlink()
        saved = self.offline()
        samples = saved['cars'][0]['samples']
        self.assertIsNone(samples[64]['world'])
        self.assertIsNone(samples[65]['speed'])
        for sample in online['cars'][0]['samples']:
            sample.pop('bev', None)
        self.assertEqual(saved['cars'], online['cars'])

    def edit_then_disconnect(self, **changes):
        metadata = self.client.get(self.editor).raise_for_status()
        current = metadata.json()['calibration']
        version = metadata.headers['X-RC-Setup']
        saved = self.client.put(self.editor + '/calibration', json=current | changes,
                                headers={'X-RC-Setup': version}).raise_for_status()
        self.assertEqual(saved.json(), current | changes)
        self.assertNotEqual(saved.headers['X-RC-Setup'], version)
        # Disconnect before any new measurement. Only durable report geometry survives.
        self.video.unlink()
        (self.folder / 'alignment.npz').unlink()
        self.client = self.desktop()
        return saved.json()

    def test_new_finish_retimes_saved_tracks_without_reopening_camera(self):
        online = self.online()
        # The opposite side of the oval is crossed at frames 92.5 and 260.
        latest = self.edit_then_disconnect(finish=[[160, 110], [160, 165]], finish_reference=120)
        saved = self.offline()
        self.assertEqual(saved['calibration'], latest)
        car, = saved['cars']
        lap, = car['laps']
        self.assertAlmostEqual(lap['lap_time'], 8.375, places=3)
        self.assertAlmostEqual(car['stats']['best_lap_time'], 8.375, places=3)
        self.assertEqual(car['stats']['measured_distance'], online['cars'][0]['stats']['measured_distance'])

    def test_new_limits_preserve_moving_camera_measurements_and_gaps(self):
        online = self.moving_camera_report()
        mask = dict(outer=[[0, 0], [6, 0], [6, 3], [0, 3]], holes=[])
        latest = self.edit_then_disconnect(drive_mask=mask)
        saved = self.offline()
        self.assertEqual(saved['calibration'], latest)
        samples = saved['cars'][0]['samples']
        self.assertIsNone(samples[64]['world'])
        self.assertIsNone(samples[65]['speed'])
        for sample in online['cars'][0]['samples']:
            sample.pop('bev', None)
        self.assertEqual(saved['cars'], online['cars'])

    def test_new_finish_outside_prepared_frames_requires_original_camera(self):
        raw = json.loads(self.samples().read_text())
        raw['end_frame'] = 360
        raw['cars'][0]['samples'] = raw['cars'][0]['samples'][:361]
        publish_tracks(self.store, 'local', self.link.id, raw)
        self.online()
        self.edit_then_disconnect(finish=[[160, 110], [160, 165]], finish_reference=380)
        self.offline(409)

    def test_stable_geometry_survives_renaming_and_same_name_media_replacement(self):
        self.online()
        motion = self.folder / 'report-motion.npz'
        previous = motion.stat().st_mtime_ns
        token = self.client.get(self.editor + '/results').headers['X-RC-Tracks']
        rename = self.client.patch(self.editor + '/cars/7', headers={'X-RC-Tracks': token}, json=dict(name='Green'))
        self.assertEqual(rename.status_code, 200)
        self.online()
        self.assertEqual(motion.stat().st_mtime_ns, previous)
        self.video.write_bytes(b'different recording')
        self.assertEqual(self.client.get(self.editor + '/results').status_code, 404)
        self.assertEqual(self.offline()['cars'][0]['name'], 'Green')

    def test_unprepared_and_damaged_geometry_require_reopening_with_the_original(self):
        path = self.folder / 'report-motion.npz'
        # Publication prepared the geometry. A run published while its video could not be decoded has none.
        path.unlink()
        self.offline(409)
        self.online()
        path.write_bytes(path.read_bytes()[:100])
        self.offline(409)
        self.online()
        self.offline()
        self.video.unlink()
        self.setup(lens=dict(K=[[300, 0, 160], [0, 300, 90], [0, 0, 1]], D=[0, 0, 0, 0, 0], width=320, height=180))
        self.offline(409)

    def test_invalid_measurements_cannot_be_rendered(self):
        path = self.samples()
        raw = json.loads(path.read_text())
        self.setup(calibration=None)
        for field, value in (('x', float('nan')), ('frame', 1.25), ('frame', raw['video']['frames'])):
            sample = raw['cars'][0]['samples'][1]
            old = sample[field]
            sample[field] = value
            path.write_text(json.dumps(raw))
            self.offline(409)
            sample[field] = old
        raw['video']['fps'] = 0
        path.write_text(json.dumps(raw))
        self.offline(409)

    def test_timing_only_report_does_not_require_an_online_open(self):
        self.video.unlink()
        self.setup(calibration=None, timing=dict(finish=[[160, 10], [160, 60]]))
        result = self.offline()
        car, = result['cars']
        self.assertEqual(len(car['laps']), 2)
        self.assertAlmostEqual(car['stats']['best_lap_time'], 8, places=2)
        self.assertIsNone(car['stats']['measured_distance'])
        self.assertTrue(all(s['speed'] is None and s['world'] is None for s in car['samples']))

    def test_changed_calibration_cannot_reuse_obsolete_measurements(self):
        self.online()
        self.video.unlink()
        calibration = self.store.report_source('local', self.session.id, self.run.id, self.link.id).setup().calibration
        points = [[calibration.points[0][0] + 5, calibration.points[0][1]], *calibration.points[1:]]
        self.setup(calibration=calibration.model_copy(update=dict(points=points)))
        self.offline(409)

    def test_only_the_current_parent_can_read_a_link_even_for_shared_media(self):
        session, version = self.workspace.import_run(self.session.id, self.link.asset_id, self.version)
        other = session.runs[1]
        self.online()
        self.video.unlink()
        for url in (report_url('0' * 24, self.run.id, self.link.id),
                    report_url(session.id, other.id, self.link.id),
                    report_url(session.id, self.run.id, other.sources[0].id)):
            self.assertEqual(self.client.get(url).status_code, 404, url)
        entry, _ = self.workspace.catalogue.move_to_trash(session, version, 0)
        self.offline(404)
        self.workspace.catalogue.restore(entry)
        self.offline()
        # Both links cover the same frames. A file copied between them is still foreign.
        path = self.samples()
        tracks = json.loads(path.read_text())
        tracks['video']['id'] = other.sources[0].id
        path.write_text(json.dumps(tracks))
        self.offline(409)

    def test_report_requires_the_authenticated_owner(self):
        self.online()
        self.video.unlink()
        credentials = dict(username='visitor', password='test-password-123')
        UserManager(str(self.root / 'users.json')).register(**credentials)
        with TestClient(create_api(self.root, serve_frontend=False)) as guest:
            self.assertEqual(guest.get(self.url).status_code, 401)
            self.assertEqual(guest.post('/api/login', json=credentials).status_code, 200)
            self.assertEqual(guest.get(self.url).status_code, 404)
