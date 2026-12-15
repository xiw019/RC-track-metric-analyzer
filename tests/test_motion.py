import math
import unittest

import numpy as np

from src.core.motion import GRAVITY, _noise, half_window, measure


def drive(fps, seconds, speed, heading=0., noise=0., seed=0):
    """Rows for a car with a given speed profile (m/s) along a fixed heading."""
    rng = np.random.default_rng(seed)
    fine = np.arange(0, seconds, .001)
    path = np.cumsum(speed(fine)) * .001
    times = np.arange(0, seconds - 1e-9, 1 / fps)
    along = np.interp(times, fine, path)
    xy = np.outer(along, [math.cos(heading), math.sin(heading)]) + rng.normal(0, noise, (len(times), 2))
    return times, [dict(frame=i, observed=True, state='tracked', world=p.tolist()) for i, p in enumerate(xy)]


def pedal(t):
    """Accelerate at 5 m/s² for 1 s, hold, then brake at 9 m/s² for 0.5 s."""
    return np.interp(t, [0, .2, 1.2, 1.6, 2.1, 2.6], [1, 1, 6, 6, 1.5, 1.5])


class MotionTests(unittest.TestCase):
    def test_speed_has_no_lag_and_follows_the_pedal(self):
        for fps in (30, 60):
            with self.subTest(fps=fps):
                times, rows = drive(fps, 2.6, pedal)
                measure(rows, fps)
                speed = np.array([np.nan if r['speed'] is None else r['speed'] / 3.6 for r in rows])
                self.assertIsNone(rows[0]['speed'])
                self.assertLess(np.nanmax(np.abs(speed - pedal(times))), .12)
                # In the middle of each pedal phase the acceleration is the true one.
                for moment, value in ((.7, 5.), (1.4, 0.), (1.85, -9.)):
                    row = rows[round(moment * fps)]
                    self.assertAlmostEqual(row['accel'], value, delta=.25)
                    self.assertAlmostEqual(row['g_long'], value / GRAVITY, delta=.03)
                    self.assertAlmostEqual(row['g_lat'], 0., delta=.03)

    def test_forward_is_the_direction_of_travel(self):
        # Braking is negative for every heading, also when x or y decreases.
        for heading in (0., 2., math.pi, -2.):
            with self.subTest(heading=heading):
                _, rows = drive(60, 2.6, pedal, heading)
                measure(rows, 60)
                self.assertLess(rows[round(1.85 * 60)]['g_long'], -.85)
                self.assertGreater(rows[round(.7 * 60)]['g_long'], .45)

    def test_position_noise_does_not_add_distance_or_top_speed(self):
        _, rows = drive(60, 4., lambda t: np.full_like(t, 2.), noise=.01)
        distance, half = measure(rows, 60)
        self.assertAlmostEqual(distance, 2. * (len(rows) - 1) / 60, delta=.02 * distance)
        self.assertLess(max(r['speed'] for r in rows[1:]) / 3.6, 2.5)
        self.assertGreater(half, .12)

    def test_window_is_short_for_exact_positions_and_long_for_noisy_ones(self):
        self.assertEqual(half_window(0., 60), .08)
        self.assertLess(half_window(.003, 60), half_window(.01, 60))
        self.assertLess(half_window(.01, 60), half_window(.01, 30))
        self.assertEqual(half_window(.05, 30), .22)
        for noise in (.004, .012):
            _, rows = drive(60, 4., pedal, noise=noise)
            found = _noise([np.array([r['world'] for r in rows])], 60)
            self.assertAlmostEqual(found, noise, delta=.3 * noise)

    def test_short_runs_give_speed_but_no_acceleration(self):
        _, rows = drive(30, .2, lambda t: np.full_like(t, 3.))
        measure(rows[:2], 30)
        self.assertAlmostEqual(rows[1]['speed'], 10.8, places=5)
        self.assertIsNone(rows[1]['accel'])


if __name__ == '__main__':
    unittest.main()
