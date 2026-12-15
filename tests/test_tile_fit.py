import unittest

import numpy as np

from src.core.tile_fit import fit_tiles, inspect_tiles


SIZE = (1280, 720)


def marks(k=0.):
    result = []
    for j in range(5):
        for i in range(7):
            z = 1 + .045 * (j - 2) + .02 * (i - 3)
            x, y = .23 * (i - 3) / z, .19 * (j - 2) / z
            scale = 640 * (1 + k * (x*x + y*y))
            result.append([639.5 + scale*x, 359.5 + scale*y, i, j])
    return result


class TileFitTests(unittest.TestCase):
    def test_inspection_projects_curved_grid_back_to_camera(self):
        points = marks(-.037)
        result = inspect_tiles(points, SIZE, 7, shape=(6,4))
        self.assertEqual(result['reference'], 7)
        self.assertEqual(len(result['lines']), 12)
        np.testing.assert_allclose(result['projected'], np.float64(points)[:,:2], atol=.08)
        self.assertLess(max(result['error_cm']), .03)
        edge = np.asarray(result['lines'][0])
        x, y = edge[-1]-edge[0]
        self.assertGreater(np.max(abs((edge-edge[0]) @ [y, -x])) / np.hypot(x, y), .5)

    def test_recovers_known_distortion_and_metric_grid(self):
        H, lens, report = fit_tiles(marks(-.037), SIZE)
        self.assertEqual(report['method'], 'radial')
        self.assertAlmostEqual(report['k1'], -.037, delta=.001)
        self.assertAlmostEqual(lens['D'][0], report['k1'])
        self.assertLess(report['rms_cm'], .02)
        self.assertGreater(report['flat_rms_cm'], 50 * report['rms_cm'])
        q = H @ [639.5, 359.5, 1.]
        np.testing.assert_allclose(q[:2] / q[2], [1.5, 1.], atol=.0001)

    def test_plain_grid_excludes_bad_label(self):
        points = marks()
        points[8][2] += 10
        _, lens, report = fit_tiles(points, SIZE)
        self.assertEqual(report['method'], 'grid')
        self.assertEqual((report['used'], report['points']), (34, 35))
        self.assertEqual(report['rejected'], [8])
        self.assertIsNone(lens)
        self.assertLess(report['rms_cm'], .01)

    def test_does_not_stack_corrections(self):
        board = dict(width=1280, height=720, K=[[640,0,639.5],[0,640,359.5],[0,0,1]],
                     D=[-.037,0,0,0,0])
        _, lens, report = fit_tiles(marks(-.037), SIZE, board)
        self.assertEqual(report['method'], 'board')
        self.assertIsNone(report['radial_rms_cm'])
        self.assertEqual(lens, board)
        self.assertLess(report['rms_cm'], .01)

    def test_rejects_invalid_or_narrow_grid(self):
        points = marks()
        for bad in (points[:11], points[:14], points + [points[1]],
                    points[:-1] + [[-1,22,6,4]], points[:-1] + [[90,90,6.1,4]]):
            with self.subTest(last=bad[-1]), self.assertRaises(ValueError):
                fit_tiles(bad, SIZE)
