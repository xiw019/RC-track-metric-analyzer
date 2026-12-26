"""Track masks are local to a calibrated recording, never to a replay crop."""
import unittest
from types import SimpleNamespace

import numpy as np
from pydantic import ValidationError

from src.core.bird import GroundMotion
from src.core.drivable import DriveMask, drive_guard, mask_origin


OUTER = [(0, 0), (5, 0), (5, 3), (0, 3)]
INFIELD = [(1, 1), (2, 1), (2, 2), (1, 2)]


class DrivableTests(unittest.TestCase):
    def setUp(self):
        # A recording at 100 px/m, with a pan on frame 1 and one failed alignment.
        transforms = np.repeat(np.eye(3)[None], 3, axis=0)
        transforms[1, 0, 2] = -150
        plane = GroundMotion(np.diag([.01, .01, 1.]), None, transforms, np.array([True, True, False]),
                             SimpleNamespace(finish=[]))
        plane.grid = plane.fit = None
        plane.corners = np.asarray(OUTER, float)
        self.plane = plane

    def test_unmarked_unrestricted(self):
        self.assertIsNone(drive_guard(None, DriveMask(outer=OUTER)))
        for empty in (None, {}, DriveMask(), dict(outer=[], holes=[])):
            self.assertIsNone(drive_guard(self.plane, empty))

    def test_world_coordinates_use_alignment_and_allow_fallback(self):
        mask = DriveMask(outer=OUTER, holes=[INFIELD, [(3, 1), (4, 1), (3, 2)]])
        allowed = drive_guard(self.plane, mask.model_dump(mode='json'))
        self.assertTrue(allowed((0, 0), 0))
        self.assertFalse(allowed((530, 150), 0))
        self.assertFalse(allowed((150, 150), 0))
        self.assertFalse(allowed((100, 150), 0))
        self.assertFalse(allowed((320, 120), 0))
        self.assertTrue(allowed((150, 150), 1))
        self.assertFalse(allowed((300, 150), 1))
        self.assertTrue(allowed((150, 150), 2))
        self.assertTrue(allowed((150, 150), 3))
        self.plane.fixed = True
        self.assertFalse(allowed((150, 150), 2))

    def test_a_point_above_the_horizon_is_off_the_track(self):
        # Rows above 100 px show no floor. A light on the wall there is not a car.
        self.plane.matrix = np.array([[.01, 0, 0], [0, .01, 0], [0, .01, -1]])
        allowed = drive_guard(self.plane, DriveMask(outer=OUTER))
        self.assertTrue(allowed((200, 200), 0))
        for y in (0, 50, 100):
            self.assertFalse(allowed((200, y), 0))
        # An unregistered frame cannot tell where the horizon is.
        self.assertTrue(allowed((200, 50), 2))

    def test_mask_origin_survives_different_overhead_crops(self):
        self.plane.corners += np.array([1., 2.])
        for left, top, ppm in [(-1, -.8, 90), (.4, .2, 168.1)]:
            start = np.array([left, top])
            bird = dict(gridOrigin=(self.plane.corners[0]-start)*ppm, ppm=ppm)
            self.assertTrue(np.allclose(mask_origin(self.plane, bird), start))
            self.plane.fit = {'points': 12}
            bird['gridOrigin'] = -start * ppm
            self.assertTrue(np.allclose(mask_origin(self.plane, bird), start))
            self.plane.fit = None

    def test_invalid_geometry_and_payload_sizes(self):
        for ring in (OUTER[:1], OUTER[:2], OUTER+[OUTER[0]],
                     [(0, 0), (1, 1), (2, 2)], [(0, 0), (4, 3), (0, 4), (3, 0)],
                     [(0, 0), (2, 0), (1, 0), (3, 3), (0, 3)],
                     OUTER+[(0, float('nan'))], OUTER+[(1e7, 2)], OUTER * 33):
            with self.subTest(ring=ring), self.assertRaises(ValidationError):
                DriveMask(outer=ring)
        for holes in ([OUTER], [INFIELD]*17, [[(-1, -1), (-1, -3), (-3, -1)]]):
            with self.assertRaises(ValidationError):
                DriveMask(outer=OUTER, holes=holes)
        with self.assertRaises(ValidationError):
            DriveMask(holes=[INFIELD])
        with self.assertRaises(ValidationError):
            DriveMask(outer=OUTER, exclusion=[INFIELD])

    def test_concave_boundary_filters_inlets_and_rejects_crossing_holes(self):
        outer = [(0, 0), (5, 0), (5, 3), (4, 3), (4, 1), (1, 1), (1, 3), (0, 3)]
        allowed = drive_guard(self.plane, DriveMask(outer=outer))
        self.assertFalse(allowed((200, 200), 0))
        self.assertTrue(allowed((200, 50), 0))
        with self.assertRaises(ValidationError):
            DriveMask(outer=outer, holes=[[(.5, 2), (4.5, 2), (2.5, .5)]])
