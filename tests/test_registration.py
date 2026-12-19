"""Rigid alignment, independent residuals and geometric failure cases."""

import math
import unittest

from src.domain.registration import Landmark, fit_alignment


class RegistrationTests(unittest.TestCase):
    def test_two_cameras_in_one_frame_with_independent_error(self):
        points = [(0., 0.), (5., 0.), (5., 4.), (0., 4.), (1., 2.)]
        for angle in (0., .27, math.pi/2, math.pi):
            c, s = math.cos(angle), math.sin(angle)

            def local(x, y):
                return (12 + c*x + s*y, 7 - s*x + c*y)

            anchors = tuple(Landmark(local(*point), point) for point in points)
            check = Landmark(local(4, 3), (4.03, 3.04))
            result = fit_alignment(anchors, (check,))
            self.assertAlmostEqual(result.check_errors_m[0], .05)
            self.assertAlmostEqual(result.scale_ratio, 1.)
            self.assertLess(max(result.fit_errors_m), 1e-12)
            self.assertEqual(result.support_m, tuple(points[:4]))
            self.assertLess(math.dist(result.project(local(2, 3)), (2, 3)), 1e-12)

    def test_scale_is_a_diagnostic_only(self):
        pairs = tuple(Landmark((x, y), (2*x, 2*y)) for x, y in [(0, 0), (2, 0), (2, 2), (0, 2)])
        result = fit_alignment(pairs[:3], pairs[3:])
        self.assertEqual(result.scale_ratio, 2)
        self.assertAlmostEqual(math.dist(result.project((0, 0)), result.project((1, 0))), 1)
        self.assertGreater(result.check_errors_m[0], 1)

    def test_reject_missing_repeated_nonfinite_collinear_and_mirrored_points(self):
        a, b, c, d = (Landmark(p, p) for p in ((0, 0), (1, 0), (0, 1), (1, 1)))
        for anchors, checks in [
            ((a, b), (d,)), ((a, b, c), ()), ((a, b, c), (a,)),
            ((a, b, c), (Landmark(d.local, b.target),)),
            ((a, b, c), (Landmark((math.nan, 1), d.target),)),
            ((a, b, Landmark((2, 0), (2, 0))), (d,)),
            ((a, b, Landmark(c.local, (0, -1))), (d,)),
        ]:
            with self.subTest(anchors=anchors), self.assertRaises(ValueError):
                fit_alignment(anchors, checks)
