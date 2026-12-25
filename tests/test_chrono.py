import math
import unittest

from src.analysis.metrics import (LIVE_GAP, SUMMARY, Chord, Motion, analyse_race,
                                  car_summary, held, measure, motion_summary, vehicle_summaries)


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
        stats = car_summary([10.0, 10.2, 9.9, 13.0, 10.1, 10.0])
        self.assertAlmostEqual(stats['average'], 10.04)
        self.assertGreater(stats['consistency'], 98)
        self.assertEqual((stats['laps'], stats['last'], stats['best']), (6, 10.0, 9.9))

    def test_few_laps_leave_out_what_cannot_be_judged(self):
        self.assertIsNone(car_summary([10.0, 10.5])['consistency'])
        self.assertEqual(car_summary([]), dict(dict.fromkeys(SUMMARY), laps=0))

    def test_a_record_must_hold_for_a_tenth_of_a_second(self):
        values = [10, 10, 30, 10, 10, 20, 20, 20, 20, 10]
        self.assertEqual(held(values, list(range(10)), 30), 20)
        # A gap in the frames breaks the run.
        self.assertIsNone(held([20, 20, 20, 20], [0, 1, 3, 4], 30))


class SummaryTests(unittest.TestCase):
    def test_a_car_without_a_floor_scale_gets_lap_values_only(self):
        summary = car_summary([10.0, 10.2])
        self.assertEqual(tuple(summary), SUMMARY)
        self.assertEqual([summary[k] for k in SUMMARY[5:]], [None] * 6)

    def test_live_motion_agrees_with_a_recording_of_the_same_drive(self):
        # 30 frames a second at 5 m/s, with 7 m/s for one second.
        x, rows, live = 0., [], Motion()
        for frame in range(120):
            x += (7 if 40 <= frame < 70 else 5) / 30
            rows.append(dict(frame=frame, observed=True, x=x, y=0.))
            live.push(100 + frame / 30, (x, 0.))
        distance = measure(rows, 30, lambda row, frame: (row['x'], row['y']), True)
        recorded = motion_summary(rows, 30, distance)
        for key, value in live.summary().items():
            self.assertAlmostEqual(value, recorded[key], places=6)
        self.assertAlmostEqual(live.peak, 25.2)

    def test_live_motion_ignores_a_jump_after_a_gap_and_a_short_spike(self):
        live = Motion()
        self.assertEqual(live.summary(), {})
        for i in range(30):
            live.push(i / 30, (i / 6, 0.))
        self.assertIsNone(live.push(1 + LIVE_GAP, (50., 0.)))
        self.assertAlmostEqual(live.summary()['distance'], 29 / 6)
        self.assertAlmostEqual(live.peak, 18)
        # A run shorter than HOLD never sets a peak.
        for i in range(3):
            live.push(3 + i / 30, (50. + 2 * i, 0.))
        self.assertAlmostEqual(live.peak, 18)

    def test_a_vehicle_joins_its_tracks_in_driving_order(self):
        def track(key, run, link, summary, *laps):
            return dict(id=key, run=run, link=link, vehicle_id='amber', summary=dict(dict.fromkeys(SUMMARY), **summary),
                        laps=[dict(at=at, duration=duration, sectors=sectors) for at, duration, sectors in laps])

        # The recording stored its later track first.
        late = track('late', 'a', 'cam', dict(peak_speed=30, distance=20, peak_g=1.5, observed=.9), (30, 9, [3, 2, 4]))
        early = track('early', 'a', 'cam', dict(peak_speed=40, distance=22, average_speed=20), (10, 8, [2, 3, 3]),
                      (19, 20, None))
        joined, = vehicle_summaries([late, early])
        self.assertEqual((joined['vehicle_id'], joined['cars']), ('amber', ['late', 'early']))
        self.assertEqual((joined['laps'], joined['last'], joined['best'], joined['average']), (3, 9, 8, 8.5))
        self.assertEqual((joined['peak_speed'], joined['peak_g'], joined['distance']), (40, 1.5, 42))
        self.assertEqual(joined['ideal'], 7)
        # The records do not hold the sample counts that these two need.
        self.assertEqual((joined['average_speed'], joined['observed']), (None, None))
        # Runs join in Session order. Their sectors belong to different start lines.
        other = track('next', 'b', 'cam2', dict(distance=None), (5, 7, [1, 1, 5]))
        joined, = vehicle_summaries([late, early, other])
        self.assertEqual((joined['last'], joined['ideal'], joined['distance']), (7, None, 42))
        # One row keeps its stored record.
        single, = vehicle_summaries([early])
        self.assertEqual({k: single[k] for k in SUMMARY}, early['summary'])

    def test_a_recorded_car_adds_held_peaks_and_the_ideal_lap(self):
        car = oval_car(1, [6.0, 6.2, 6.1])
        race = analyse_race([car], 30, {1: 55.5})
        summary = race['cars']['1']['summary']
        self.assertEqual((summary['laps'], summary['best'], summary['distance']), (3, 6.0, 55.5))
        self.assertEqual(summary['ideal'], race['cars']['1']['ideal']['time'])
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
        ideal = race['cars']['1']['ideal']
        self.assertLessEqual(ideal['time'], 6.0 + 1e-9)
        self.assertEqual(race['cars']['2']['summary']['best'], 6.3)

    def test_without_floor_positions_only_lap_times_are_analysed(self):
        car = oval_car(1, [6.0, 6.2, 6.1])
        for s in car['samples']:
            s['world'] = None
        race = analyse_race([car], 30)
        self.assertNotIn('corners', race)
        self.assertEqual(race['cars']['1']['summary']['laps'], 3)
        self.assertEqual(race['cars']['1']['laps'], {})


if __name__ == '__main__':
    unittest.main()
