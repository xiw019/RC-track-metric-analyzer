import math
import unittest

from src.analysis.metrics import SUMMARY, Chord, analyse_race, car_summary, held, lap_stats


def oval_car(car_id, lap_times, fps=30, slow_corner=True):
    """A car circling an oval with 6 m straights, slowest in the middle of each end."""
    samples, laps, frame, t0 = [], [], 0, 0.0
    straight, radius = 6.0, 1.0
    length = 2 * straight + 2 * math.pi * radius
    for number, lap_time in enumerate(lap_times, 1):
        n = round(lap_time * fps)
        start = frame
        for i in range(n):
            u = i / n
            # Spend more time in the corners than on the straights.
            c = (straight + math.pi * radius / 2) / length
            wave = math.sin(4 * math.pi * (u - c)) - math.sin(-4 * math.pi * c)
            d = (u - .06 * wave if slow_corner else u) * length
            samples.append(dict(frame=frame, observed=True, world=list(point(d)),
                                speed=None, accel=None, g_total=None))
            frame += 1
        laps.append(dict(lap_number=number, start_frame=start, end_frame=frame, lap_time=lap_time,
                         start_time=t0, estimated=False))
        t0 += lap_time
    samples.append(dict(frame=frame, observed=True, world=list(point(0)),
                        speed=None, accel=None, g_total=None))
    for a, b in zip(samples, samples[1:]):
        b['speed'] = math.dist(a['world'], b['world']) * fps * 3.6
    for a, b in zip(samples, samples[1:]):
        if a['speed'] is not None and b['speed'] is not None:
            b['accel'] = (b['speed'] - a['speed']) / 3.6 * fps
    return dict(id=car_id, samples=samples, laps=laps)


def point(d, straight=6.0, radius=1.0):
    length = 2 * straight + 2 * math.pi * radius
    d %= length
    if d < straight:
        return d, 0.0
    d -= straight
    if d < math.pi * radius:
        a = d / radius
        return straight + radius * math.sin(a), radius - radius * math.cos(a)
    d -= math.pi * radius
    if d < straight:
        return straight - d, 2 * radius
    a = (d - straight) / radius
    return -radius * math.sin(a), radius + radius * math.cos(a)


class LapStatsTests(unittest.TestCase):
    def test_slow_laps_leave_the_average_and_consistency(self):
        stats = lap_stats([10.0, 10.2, 9.9, 13.0, 10.1, 10.0])
        self.assertEqual(stats['clean'], [True, True, True, False, True, True])
        self.assertAlmostEqual(stats['average'], 10.04)
        self.assertAlmostEqual(stats['best5'], (9.9 + 10.0 + 10.0 + 10.1 + 10.2) / 5)
        self.assertAlmostEqual(stats['best3_run'], 30.1)
        self.assertGreater(stats['consistency'], 98)

    def test_few_laps_leave_out_what_cannot_be_judged(self):
        stats = lap_stats([10.0, 10.5])
        self.assertIsNone(stats['best5'])
        self.assertIsNone(stats['best3_run'])
        self.assertIsNone(stats['consistency'])
        self.assertIsNone(lap_stats([]))

    def test_a_record_must_hold_for_a_tenth_of_a_second(self):
        values = [10, 10, 30, 10, 10, 20, 20, 20, 20, 10]
        self.assertEqual(held(values, list(range(10)), 30), 20)
        # A gap in the frames breaks the run.
        self.assertIsNone(held([20, 20, 20, 20], [0, 1, 3, 4], 30))


class SummaryTests(unittest.TestCase):
    def test_a_live_car_gets_lap_values_and_no_motion(self):
        summary = car_summary([10.0, 10.2, 9.9, 13.0, 10.1, 10.0])
        self.assertEqual(tuple(summary), SUMMARY)
        self.assertEqual((summary['laps'], summary['last'], summary['best']), (6, 10.0, 9.9))
        # The slow lap is in neither the average nor the consistency.
        self.assertAlmostEqual(summary['average'], 10.04)
        self.assertGreater(summary['consistency'], 98)
        self.assertEqual([summary[k] for k in SUMMARY[5:]], [None] * 6)
        self.assertEqual(car_summary([])['laps'], 0)
        self.assertIsNone(car_summary([])['average'])

    def test_a_recorded_car_adds_held_peaks_and_the_ideal_lap(self):
        car = oval_car(1, [6.0, 6.2, 6.1])
        race = analyse_race([car], 30, {1: 55.5})
        summary = race['cars']['1']['summary']
        self.assertEqual((summary['laps'], summary['best'], summary['distance']), (3, 6.0, 55.5))
        self.assertEqual(summary['ideal'], race['cars']['1']['ideal']['time'])
        self.assertEqual(summary['peak_speed'], race['cars']['1']['top_speed'])
        self.assertEqual(summary['peak_g'], race['cars']['1']['max_g'])
        speeds = [s['speed'] for s in car['samples'] if s['speed'] is not None]
        self.assertLessEqual(summary['peak_speed'], max(speeds))
        self.assertAlmostEqual(summary['average_speed'], sum(speeds) / len(speeds))
        self.assertEqual(summary['observed'], 1)

    def test_one_chord_reads_speed_for_frames_and_for_capture_seconds(self):
        frames, seconds = Chord(1, rate=30), Chord(.2)
        for i in range(8):
            by_frame, step = frames.push(i, (i * .1, 0.))
            by_time, _ = seconds.push(i / 30, (i * .1, 0.))
            if i:
                # 0.1 m per frame at 30 fps is 3 m/s.
                self.assertAlmostEqual(by_frame, 10.8)
                self.assertAlmostEqual(by_time, 10.8)
                self.assertAlmostEqual(step, .1)
        self.assertEqual(len(frames.window), 5)
        # A missing frame, a correction or a late capture starts a new run without a reading.
        self.assertEqual(frames.push(9, (.9, 0.)), (None, 0.))
        self.assertEqual(frames.push(10, (1., 0.), restart=True), (None, 0.))
        self.assertEqual(seconds.push(7 / 30 + .21, (1., 0.)), (None, 0.))


class RaceTests(unittest.TestCase):
    def test_sectors_add_up_to_the_lap_and_corners_are_found(self):
        cars = [oval_car(1, [6.0, 6.2, 6.1]), oval_car(2, [6.4, 6.3, 6.5])]
        race = analyse_race(cars, 30)
        self.assertAlmostEqual(race['length'], 2 * 6 + 2 * math.pi, delta=.4)  # Smoothing cuts the corners slightly.
        self.assertEqual(len(race['corners']), 2)
        laps = race['cars']['1']['laps']
        self.assertEqual(set(laps), {'1', '2', '3'})
        for number, lap_time in zip('123', [6.0, 6.2, 6.1]):
            self.assertAlmostEqual(sum(laps[number]['sectors']), lap_time, delta=.01)
            self.assertAlmostEqual(laps[number]['time'][-1], lap_time, delta=.01)
            self.assertEqual(len(laps[number]['brakes']), 2)
        ideal = race['cars']['1']['ideal']
        self.assertLessEqual(ideal['time'], 6.0 + 1e-9)
        self.assertEqual(race['cars']['2']['stats']['best'], 6.3)

    def test_without_floor_positions_only_lap_times_are_analysed(self):
        car = oval_car(1, [6.0, 6.2, 6.1])
        for s in car['samples']:
            s['world'] = None
        race = analyse_race([car], 30)
        self.assertNotIn('corners', race)
        self.assertEqual(race['cars']['1']['stats']['laps'], 3)
        self.assertEqual(race['cars']['1']['laps'], {})


if __name__ == '__main__':
    unittest.main()
