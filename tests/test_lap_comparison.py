import math
import unittest

from src.analysis import metrics

RADIUS, LAP = 1., 5.    # m and s. Small enough that smoothing cuts the corner.


def circle(fps):
    """Measured samples of a car that drives one circle, with its lap bounds."""
    samples = []
    for frame in range(-fps, round(fps * (LAP + 1))):
        angle = 2 * math.pi * frame / fps / LAP
        samples.append(dict(frame=frame, observed=True, state='tracked',
                            world=[RADIUS * math.cos(angle), RADIUS * math.sin(angle)]))
    metrics.measure(samples, fps, lambda sample, _: sample['world'], True)
    metrics.acceleration(samples, fps)
    return samples, fps, 0., LAP


class LapComparisonTests(unittest.TestCase):
    def test_the_frame_rate_does_not_change_the_lap_length(self):
        lengths = [metrics.aligned_lap(lap, lap)['length'] for lap in map(circle, (30, 60, 120))]
        self.assertLess(max(lengths) - min(lengths), .015)
        self.assertAlmostEqual(lengths[1], 2 * math.pi * RADIUS, delta=.06)

    def test_a_gap_at_the_line_does_not_exclude_the_fastest_lap(self):
        samples = circle(60)[0]
        def lap(number, time, estimated):
            bounds = dict(lap_number=number, lap_time=time, start_frame=0, end_frame=300, estimated=estimated)
            return bounds, metrics.lap_series(samples, bounds)
        self.assertEqual(metrics.align_laps({1: lap(1, 5., True), 2: lap(2, 5.1, False)})['reference'], 1)

    def test_an_even_lap_has_an_even_time_curve(self):
        # Two frame rates put the positions at different places on the reference line.
        time = metrics.aligned_lap(circle(60), circle(30))['time']
        steps = [b - a for a, b in zip(time, time[1:])]
        self.assertLess(max(abs(step - LAP / 200) for step in steps[5:-5]), .003)

    def test_a_lap_without_enough_positions_has_no_comparison(self):
        samples, *bounds = circle(60)
        self.assertIsNone(metrics.aligned_lap((samples, *bounds), (samples[:62], *bounds)))

    def test_a_braking_point_is_where_hard_slowing_starts(self):
        def braking(*pieces, lost=()):
            # One value of acceleration per frame at 60 frames per second, at a steady 1 m per frame.
            values = [value for value, count in pieces for _ in range(count)]
            samples = [dict(frame=i, observed=i not in lost, world=[float(i), 0.], speed=20.,
                            accel=None if i in lost else value) for i, value in enumerate(values)]
            lap = dict(lap_number=1, lap_time=(len(values) - 1) / 60, start_frame=0, end_frame=len(values) - 1)
            return metrics.align_laps({1: (lap, metrics.lap_series(samples, lap))})['laps'][1]['braking']
        zone, = braking((0., 100), (-4., 40), (0., 160))
        # One frame is 1 m here. Smoothing moves the ends of the reference by less than that.
        self.assertAlmostEqual(zone['start'], 100, delta=1)
        self.assertAlmostEqual(zone['end'], 139, delta=1)
        self.assertAlmostEqual(zone['at'], 100 / 60, places=3)
        self.assertAlmostEqual(zone['until'], 139 / 60, places=3)
        self.assertEqual(zone['speed'], 20)
        # Gentle slowing and a short dip are not braking. A short pause does not split a zone.
        self.assertEqual(braking((0., 100), (-1.9, 40), (0., 60), (-4., 4), (0., 96)), [])
        self.assertEqual(len(braking((0., 100), (-4., 20), (0., 3), (-4., 20), (0., 157))), 1)
        # Nobody saw where these started.
        self.assertEqual(braking((-4., 20), (0., 280)), [])
        self.assertEqual(braking((0., 100), (-4., 40), (0., 160), lost=range(95, 105)), [])


if __name__ == '__main__':
    unittest.main()
