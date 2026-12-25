import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import HTTPException

from src.analysis.metrics import acceleration
from src.core.bird import TrackPlane, file_key
from src.domain.activity import SourceLink
from src.web.services.activity_catalogue import RunRecording
from src.web.services.recording_store import ReportSource, Setup
from src.web.services.report_projection import load_projection, projection_key, save_projection
from src.web.measurements import analyse, matrix_for
from src.web.schemas import Calibration


class ProjectionCoverageTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.video = root / 'oval.avi'
        self.video.touch()
        link = SourceLink('link', 'asset', self.video.name, *file_key(self.video), 12)
        self.source = ReportSource(root, link.id, RunRecording('session', 'run', link))
        self.source.folder.mkdir(parents=True)
        self.raw = dict(video=dict(frames=12), start_frame=4, end_frame=7)
        self.cal = Calibration(points=[[0, 0], [200, 0], [200, 100], [0, 100]], width=2, height=1,
                               reference=2, finish=[[100, 0], [100, 100]], finish_reference=10)

    def align(self, cal):
        def register(path, reference, anchors, *, frame_range, finish_frame, progress):
            transforms = np.tile(np.eye(3), (12, 1, 1))
            ok = np.zeros(12, bool)
            ok[reference] = True
            if finish_frame is not None:
                transforms[finish_frame, 0, 2] = 12
                ok[finish_frame] = True
            return transforms, ok

        with patch('src.core.bird.align_frames', side_effect=register):
            return TrackPlane(self.video, self.source.folder, cal, matrix_for(cal), frame_range=(4, 7)).ground

    def test_clearing_an_extra_finish_matches_fresh_fixed_camera_registration(self):
        motion = self.align(self.cal)
        key = projection_key(self.source, self.raw, Setup(calibration=self.cal))
        self.assertFalse(motion.fixed)
        self.assertTrue(save_projection(self.source, key, motion))
        for line in (dict(finish=[]), dict(finish_reference=2), dict(finish_reference=4), dict(finish_reference=7)):
            cal = self.cal.model_copy(update=line)
            fresh = self.align(cal)
            offline = load_projection(self.source, self.raw, Setup(calibration=cal))
            self.assertTrue(offline.fixed)
            np.testing.assert_array_equal(offline.ok, fresh.ok)
            np.testing.assert_array_equal(offline.transforms, fresh.transforms)
            self.assertEqual(offline.finish, fresh.finish)
        newer = self.cal.model_copy(update={'finish_reference': 9})
        with self.assertRaises(HTTPException) as error:
            load_projection(self.source, self.raw, Setup(calibration=newer))
        self.assertEqual(error.exception.status_code, 409)

    def test_relabelled_finish_frame_cannot_supply_a_different_registration(self):
        motion = self.align(self.cal)
        key = projection_key(self.source, self.raw, Setup(calibration=self.cal))
        self.assertTrue(save_projection(self.source, key, motion))
        archive = self.source.folder / 'report-motion.npz'
        with np.load(archive, allow_pickle=False) as stored:
            fields = dict(stored)
        np.savez(archive, **(fields | {'extra': 9}))
        with self.assertRaises(HTTPException) as error:
            load_projection(self.source, self.raw, Setup(calibration=self.cal.model_copy(update={'finish_reference': 9})))
        self.assertEqual(error.exception.status_code, 409)

    def test_finish_on_the_reference_frame_needs_no_extra_registration(self):
        cal = self.cal.model_copy(update=dict(finish_reference=2))
        motion = self.align(cal)
        self.assertTrue(motion.fixed)
        key = projection_key(self.source, self.raw, Setup(calibration=cal))
        self.assertTrue(save_projection(self.source, key, motion))
        self.assertEqual(load_projection(self.source, self.raw, Setup(calibration=cal)).finish, motion.finish)
        with self.assertRaises(HTTPException) as error:
            load_projection(self.source, self.raw, Setup(calibration=cal.model_copy(update=dict(finish_reference=0))))
        self.assertEqual(error.exception.status_code, 409)

    def test_a_changed_lens_cannot_reuse_saved_geometry(self):
        lens = dict(K=[[500, 0, 100], [0, 500, 50], [0, 0, 1]], D=[0, 0, 0, 0, 0], width=200, height=100)
        setup = Setup(calibration=self.cal)
        self.assertTrue(save_projection(self.source, projection_key(self.source, self.raw, setup), self.align(self.cal)))
        load_projection(self.source, self.raw, setup)
        with self.assertRaises(HTTPException) as error:
            load_projection(self.source, self.raw, Setup(calibration=self.cal, lens=lens))
        self.assertEqual(error.exception.status_code, 409)


class BirdTests(unittest.TestCase):
    def test_tangent_units_and_turns(self):
        for fps in (30, 60):
            for rate, expected in ((3., 'accel'),(-3., 'decel'),(0.,'steady')):
                rows = [dict(frame=i, observed=True, world=[5*t+rate*t*t/2,3.])
                        for i,t in enumerate(np.arange(fps)/fps)]
                acceleration(rows, fps)
                self.assertEqual(rows[fps//2]['phase'], expected)
                self.assertAlmostEqual(rows[fps//2]['accel'], rate)
            circle = [dict(frame=i, observed=True, world=[np.cos(t),np.sin(t)])
                      for i,t in enumerate(4*np.arange(fps)/fps)]
            acceleration(circle, fps)
            self.assertLess(max(abs(s['accel'] or 0) for s in circle), 1e-8)

    def test_gaps_are_not_smoothed_over(self):
        rows = [dict(frame=i,observed=i!=16,world=[i/10+(100 if i>=32 else 0),0],
                     state='corrected' if i==32 else 'tracked') for i in range(49)]
        acceleration(rows, 30)
        self.assertEqual(rows[24]['phase'],'steady')
        for i in (11,15,16,17,21,29,31,32,34):
            self.assertIsNone(rows[i]['accel'])

    def test_registration_and_ground_anchor(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            video = folder / 'clip.avi'
            writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),30,(320,200))
            for _ in range(15):
                writer.write(np.full((200,320,3), 110, np.uint8))
            writer.release()
            cal = Calibration(points=[[50,40],[250,40],[250,140],[50,140]],
                              width=2,height=1,finish=[[150,40],[150,140]])
            matrices = np.tile(np.eye(3),(15,1,1))
            matrices[:,0,2] = -np.arange(15)
            ok = np.ones(15,bool)
            ok[7] = False
            with patch('src.core.bird.align_frames', return_value=(matrices, ok)):
                plane = TrackPlane(video,folder,cal,matrix_for(cal))
            raw = dict(video=dict(fps=30),cars=[dict(id=8, samples=[
                dict(x=150+i,y=90,observed=True,frame=i) for i in range(15)])])
            result = analyse(raw,cal,plane)
            plane.render(result, 'v')
            rows = result['cars'][0]['samples']
            self.assertTrue(np.allclose(np.subtract(rows[10]['world'], plane.corners[0]), [1,.5]))
            np.testing.assert_allclose(plane.reference_pixels([rows[10]['world']]), [[150,90]], atol=1e-5)
            self.assertIsNone(rows[7]['bev'])
            self.assertIsNone(rows[8]['speed'])
            self.assertAlmostEqual(rows[6]['speed'],0)
            view = result['bird']
            self.assertEqual(view['aligned'],14)
            self.assertFalse(view['uneven'])
            # The driver exchanged width and height.
            turned = cal.model_copy(update=dict(width=1, height=2))
            with patch('src.core.bird.align_frames', return_value=(matrices, ok)):
                self.assertTrue(TrackPlane(video, folder, turned, matrix_for(turned)).uneven)
            self.assertTrue(np.allclose(np.subtract(rows[5]['bev'],view['gridOrigin']),
                                        np.array([1,.5])*view['ppm'],atol=.002))
            self.assertAlmostEqual(rows[5]['bev'][0],view['finish'][0][0])
            self.assertTrue(next(folder.glob('bird-*.jpg')).stat().st_size>0)
            json.dumps(result,allow_nan=False)

    def test_lens_and_plane_use_same_pixels(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            video = folder/'race.mov'
            video.touch()
            K = np.array([[500.,0,320],[0,500.,240],[0,0,1]])
            D = np.array([-.11,.012,0.,0.,0.])
            lens = dict(K=K.tolist(), D=D.tolist(), width=640,height=480)
            coords = np.array([[-.5,-.4,1],[.5,-.4,1],[.5,.4,1],[-.5,.4,1],[.2,-.1,1]])
            distorted = cv2.projectPoints(coords,np.zeros(3),np.zeros(3),K,D)[0][:,0]
            cal = Calibration(points=distorted[:4].tolist(),width=1,height=.8)
            with patch('src.core.bird.align_frames',return_value=(np.eye(3)[None],np.array([True]))):
                plane = TrackPlane(video,folder,cal,matrix_for(cal),lens=lens)
            self.assertTrue(np.allclose(np.subtract(plane.world(distorted[4],0),plane.world(distorted[0],0)),
                                        [.7,.3],atol=1.e-4))
            world = [plane.world(point, 0) for point in distorted]
            np.testing.assert_allclose(plane.reference_pixels(world), distorted, atol=.001)
