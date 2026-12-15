import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.core.bird import TrackPlane, acceleration, file_key
from src.web.api import Calibration, matrix_for, analyse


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
            (folder/'floor.json').write_text(json.dumps(dict(
                pixels=cal.points, tiles=[[0,0],[4,0],[4,2],[0,2]], shape=[4,2],file=file_key(video))))
            matrices = np.tile(np.eye(3),(15,1,1))
            matrices[:,0,2] = -np.arange(15)
            ok = np.ones(15,bool)
            ok[7] = False
            with patch('src.core.bird.align_frames', return_value=(matrices, ok)):
                plane = TrackPlane(video,folder,cal,matrix_for(cal))
            raw = dict(video=dict(fps=30),cars=[dict(samples=[
                dict(x=150+i,y=90,observed=True,frame=i) for i in range(15)])])
            result = analyse(raw,cal,plane)
            plane.render(result, 'v')
            rows = result['cars'][0]['samples']
            self.assertTrue(np.allclose(rows[10]['world'], [1,.5]))
            np.testing.assert_allclose(plane.reference_pixels([rows[10]['world']]), [[150,90]], atol=1e-5)
            self.assertIsNone(rows[7]['bev'])
            self.assertIsNone(rows[8]['speed'])
            self.assertAlmostEqual(rows[6]['speed'],0)
            view = result['bird']
            self.assertEqual(view['aligned'],14)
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
            (folder/'lens.json').write_text(json.dumps(dict(K=K.tolist(), D=D.tolist(), width=640,height=480)))
            coords = np.array([[-.5,-.4,1],[.5,-.4,1],[.5,.4,1],[-.5,.4,1],[.2,-.1,1]])
            distorted = cv2.projectPoints(coords,np.zeros(3),np.zeros(3),K,D)[0][:,0]
            cal = Calibration(points=distorted[:4].tolist(),width=1,height=.8)
            with patch('src.core.bird.align_frames',return_value=(np.eye(3)[None],np.array([True]))):
                plane = TrackPlane(video,folder,cal,matrix_for(cal))
            self.assertTrue(np.allclose(np.subtract(plane.world(distorted[4],0),plane.world(distorted[0],0)),
                                        [.7,.3],atol=1.e-4))
            world = [plane.world(point, 0) for point in distorted]
            np.testing.assert_allclose(plane.reference_pixels(world), distorted, atol=.001)
