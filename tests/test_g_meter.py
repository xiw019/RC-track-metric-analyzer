import math
import unittest

from src.analysis.metrics import acceleration


G = 9.80665
FIELDS = ('g_long', 'g_lat', 'g_total', 'turn_rate_dps')


def track(fps, position):
    return [dict(frame=i, observed=True, state='tracked', world=position(i / fps - 1))
            for i in range(2 * fps + 1)]


class GMeterTests(unittest.TestCase):
    def test_straight_acceleration_and_braking(self):
        for fps in (30, 60):
            for a in (-3., 0., 3.):
                with self.subTest(fps=fps, acceleration=a):
                    rows = track(fps, lambda t: [4*t + a*t*t/2, 1.])
                    acceleration(rows, fps)
                    s = rows[fps]
                    self.assertAlmostEqual(s['g_long'], a/G, places=5)
                    self.assertAlmostEqual(s['g_lat'], 0., places=5)
                    self.assertAlmostEqual(s['g_total'], abs(a)/G, places=5)
                    self.assertAlmostEqual(s['turn_rate_dps'], 0., places=5)

    def test_signed_constant_radius_turns_across_heading_wrap(self):
        # Ground Y increases downwards. At t=0 the clockwise path heads left,
        # so a naive difference of atan2 angles would cross the ±pi boundary.
        radius = 1.5
        for fps in (30, 60):
            for omega in (-2., 2.):
                with self.subTest(fps=fps, omega=omega):
                    rows = track(fps, lambda t: [-radius * math.sin(omega*t),
                                                 radius * math.cos(omega*t)])
                    acceleration(rows, fps)
                    lateral = radius * abs(omega) * omega / G
                    for s in rows[fps-1:fps+2]:
                        self.assertAlmostEqual(s['turn_rate_dps'], math.degrees(omega), delta=4.)
                        self.assertAlmostEqual(s['g_lat'], lateral, delta=.025)
                        self.assertAlmostEqual(s['g_long'], 0., delta=.001)
                        self.assertAlmostEqual(s['g_total'], abs(lateral), delta=.025)

    def test_combined_load_during_an_accelerating_turn(self):
        # At t=0, velocity is (3, 0) m/s and acceleration is (2, 4) m/s².
        rows = track(60, lambda t: [3*t + t*t, 2*t*t])
        acceleration(rows, 60)
        s = rows[60]
        self.assertAlmostEqual(s['g_long'], s['accel']/G, places=5)
        self.assertAlmostEqual(s['g_long'], 2/G, delta=.02)
        self.assertAlmostEqual(s['g_lat'], 4/G, delta=.025)
        self.assertAlmostEqual(s['g_total'], math.hypot(s['g_long'], s['g_lat']), places=5)

    def test_no_reading_at_rest_or_during_a_tracking_break(self):
        rows = track(30, lambda t: [2., 1.])
        acceleration(rows, 30)
        for field in FIELDS:
            self.assertIsNone(rows[30][field])
        for change in (dict(observed=False), dict(world=None), dict(state='corrected'), None):
            with self.subTest(change=change):
                rows = track(30, lambda t: [3*t, 0.])
                if change is None:
                    del rows[30]
                else:
                    rows[30].update(change)
                acceleration(rows, 30)
                for field in FIELDS:
                    for s in rows[29:32]:
                        self.assertIsNone(s[field])
                    for s in (rows[15], rows[-15]):
                        self.assertAlmostEqual(s[field], 0., places=5)
