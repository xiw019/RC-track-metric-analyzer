"""Regression checks shared by recorded and live tracking."""
import unittest
from unittest.mock import patch

import numpy as np

from src.core.foreground import Foreground
from src.core.hybrid_tracker import HybridTrackSample
from src.core.motion_lock import MotionLock
from src.core.tracker_factory import create_tracker
from src.core.traffic import TrafficTracker
from src.live.rejoin import _Body
from src.live.timing import LiveTracker
from src.web.services.tracking_samples import restore_prefix


ROAD = np.full((160, 320, 3), 45, np.uint8)
CARS = [dict(id=8, name='Red', bbox=(78, 60, 18, 10)),
        dict(id=3, name='Blue', bbox=(146, 60, 18, 10))]


def scene(visible, dx=0):
    image = ROAD.copy()
    for x in (78, 146, 209)[:visible]:
        image[60:70, x+dx:x+dx+18] = 225
    return image


def start(visible, count, learn=True):
    cars = CARS[:count]
    tracker = create_tracker(scene(visible), [c['bbox'] for c in cars], ROAD, 30.,
                             learn_appearance=learn, frame_count=8)
    return tracker, dict(cars=tracker.initial_cars(cars, 17))


class TrackerAdapterTests(unittest.TestCase):
    def test_real_engines_keep_selection_order_and_source_frames(self):
        reid = dict(model='kernel_ridge', views=[1, 1], reidentified=0)
        for visible, count, engine, stats in (
            (3, 1, 'traffic', dict(high=1, low=0, merges=[0, 0])),
            (3, 2, 'traffic', dict(high=2, low=0, merges=[0, 0], reid=reid, appearance_status='short')),
            (2, 2, 'joint', dict(high=2, low=0, reid=reid, appearance_status='unavailable')),
            (1, 1, 'motion-lock', None),
            (0, 1, 'hybrid', None),
        ):
            with self.subTest(engine=engine, count=count):
                tracker, result = start(visible, count)
                self.assertEqual(tracker.engine, engine)
                self.assertEqual(callable(tracker.prepare), engine == 'traffic')
                image = scene(visible, 3)
                options = dict(prepared=tracker.prepare(image)) if tracker.prepare else {}
                tracker.advance(result, 18, 17, image, **options)
                for car, source in zip(result['cars'], CARS[:count], strict=True):
                    self.assertEqual((car['id'], car['name']), (source['id'], source['name']))
                    seed, row = car['samples']
                    self.assertEqual((seed['frame'], seed['bbox']), (17, list(source['bbox'])))
                    self.assertEqual((row['frame'], row['state'], row['observed']), (18, 'tracked', True))
                    if visible:
                        self.assertEqual(row['x'], source['bbox'][0] + 12)
                self.assertEqual(tracker.association(), stats)

    def test_prepared_frames_still_use_current_track_limits(self):
        boxes = [car['bbox'] for car in CARS]
        fallback = create_tracker(scene(3), boxes, ROAD, 30., lambda p: p[0] < 200, learn_appearance=False)
        self.assertEqual(fallback.engine, 'joint')
        tracker, result = start(3, 2)
        image = scene(3, 3)
        prepared = tracker.prepare(image)
        with patch.object(Foreground, 'prepare', side_effect=AssertionError('Duplicate extraction')):
            tracker.advance(result, 18, 17, image, allowed=lambda p: p[0] < 120, prepared=prepared)
        self.assertEqual([c['samples'][-1]['observed'] for c in result['cars']], [True, False])

    def test_motion_lock_confirms_the_previous_frame_only(self):
        tracker, result = start(1, 1)
        rows = result['cars'][0]['samples']
        for index, image in enumerate((ROAD, ROAD, ROAD, scene(1, 40)), 18):
            tracker.advance(result, index, 17, image)
        self.assertEqual((rows[-1]['state'], rows[-1]['observed']), ('lost', False))
        tracker.advance(result, 22, 17, scene(1, 44))
        self.assertFalse(rows[-3]['observed'])
        self.assertEqual([(r['frame'], r['x'], r['state'], r['observed']) for r in rows[-2:]],
                         [(21, 127, 'reacquired', True), (22, 131, 'tracked', True)])

    def test_unexpected_motion_confirmation_cannot_replace_a_measured_sample(self):
        def update(backend, image, elapsed):
            backend.confirmed = HybridTrackSample(elapsed-1, (51, 65), (42, 60, 18, 10), 'reacquired')
            return HybridTrackSample(elapsed, (93, 65), (84, 60, 18, 10), 'tracked')

        tracker, result = start(1, 1)
        tracker.advance(result, 18, 17, scene(1, 3))
        rows = result['cars'][0]['samples']
        measured = dict(rows[-1])
        self.assertTrue(measured['observed'])
        with patch.object(MotionLock, 'update', update):
            tracker.advance(result, 19, 17, scene(1, 6))
        self.assertEqual(rows[-2], measured)

    def test_missing_or_extra_rows_are_rejected(self):
        row = HybridTrackSample(1, (90, 65), (81, 60, 18, 10), 'tracked')
        for count in (1, 3):
            with self.subTest(count=count), patch.object(TrafficTracker, 'update', return_value=[row] * count):
                tracker, result = start(3, 2)
                with self.assertRaises(ValueError):
                    tracker.advance(result, 18, 17, ROAD)

    def test_late_revisions_respect_the_saved_prefix_and_observations(self):
        tracker, result = start(3, 1)
        result.update(video=dict(id='race', frames=100), start_frame=17)
        old = dict(video=result['video'], start_frame=15, end_frame=30,
                   cars=[dict(CARS[1], samples=[dict(frame=i, observed=False) for i in range(15, 19)])])
        with self.assertRaisesRegex(ValueError, 'same car'):
            restore_prefix(old, result, 17)
        self.assertEqual(result['start_frame'], 17)
        self.assertEqual(len(result['cars'][0]['samples']), 1)
        result['cars'][0].update(id=3, name='Blue')
        restore_prefix(old, result, 17)
        self.assertEqual(result['cars'][0]['bbox'], CARS[1]['bbox'])

        def update(backend, image, elapsed):
            self.assertFalse(backend.revisions)
            backend.reid_hits.clear()
            if elapsed == 3:
                backend.revisions[0] = [HybridTrackSample(i, (200+i, 65), (191+i, 60, 18, 10), 'reacquired')
                                        for i in (-1, 0, 1, 2, 3)]
                backend.reid_hits = {0}
            return [HybridTrackSample(elapsed, (90, 65), (81, 60, 18, 10),
                                      'lost' if elapsed == 1 else 'tracked')]

        with patch.object(TrafficTracker, 'update', update):
            for frame in (18, 19, 20, 21):
                tracker.advance(result, frame, 17, ROAD)
        car, = result['cars']
        self.assertEqual((car['id'], car['name'], result['start_frame'], result['corrected_frame']),
                         (3, 'Blue', 15, 17))
        rows = car['samples']
        self.assertEqual(rows[:2], [dict(frame=i, observed=False) for i in (15, 16)])
        self.assertEqual([(r['frame'], r['x'], r['state']) for r in rows[2:6]],
                         [(17, 87, 'corrected'), (18, 201, 'reacquired'),
                          (19, 90, 'tracked'), (20, 90, 'tracked')])
        self.assertEqual([r['frame'] for r in rows if r.get('reidentified')], [20])

    def test_return_statistics_and_reid_hits_belong_to_the_right_car(self):
        def update(backend, image, elapsed):
            backend.reid_hits, backend.reidentified = {1}, 1
            backend.appearance_status, backend.returns = 'active', 2
            backend.merges, backend.releases = 5, 4
            return backend.initial_samples

        tracker, result = start(3, 2)
        with patch.object(TrafficTracker, 'update', update):
            tracker.advance(result, 18, 17, ROAD)
        self.assertEqual([c['id'] for c in result['cars'] if c['samples'][-1].get('reidentified')], [3])
        self.assertEqual(tracker.association(), dict(
            high=0, low=0, merges=[5, 4], appearance_status='active', appearance_returns=2,
            reid=dict(model='kernel_ridge', views=[1, 1], reidentified=1)))
        for visible in (2, 3):
            tracker, _ = start(visible, 2, learn=False)
            self.assertEqual(tracker.association()['appearance_status'], 'off')

    def test_live_rejoin_waits_for_four_positions_even_at_low_frame_rates(self):
        for fps, required in ((15, 4), (20, 4), (30, 5)):
            with self.subTest(fps=fps):
                live = LiveTracker(17, scene(3), [ROAD], CARS[:1], fps, [(5, 5), (5, 100)])
                self.assertEqual(live.engine, 'traffic')
                for step in range(1, required + 2):
                    image = ROAD.copy()
                    x = 78 + 10 * step
                    image[112:122, x:x + 18] = 225
                    live.update(17 + step, image)
                    row = live.result['cars'][0]['samples'][-1]
                    self.assertEqual(row['observed'], step >= required, step)
                    if step >= required:
                        self.assertEqual((row['x'], row['y']), (x + 9, 117))

    def test_live_rejoin_fills_only_gaps_and_resumes_from_the_returned_body(self):
        def rejoin(image, now, cars):
            if now not in (20, 21):
                return {}
            path = []
            for frame in range(16, now + 1):
                x = 200 + 4 * (frame - 17)
                path.append((frame, (x, 95), (x - 9, 90, 18, 10)))
            return {len(cars) - 1: _Body(path=path)}

        for visible, count, engine in ((2, 2, 'joint'), (3, 2, 'traffic'), (3, 1, 'traffic')):
            with self.subTest(engine=engine, count=count):
                live = LiveTracker(17, scene(visible), [ROAD], CARS[-count:], 30., [(5, 5), (5, 100)])
                self.assertEqual(live.engine, engine)
                with patch.object(live.rejoin, 'update', side_effect=rejoin):
                    live.update(18, scene(visible, 3))
                    live.update(19, ROAD)
                    self.assertFalse(live.position(count - 1)['observed'])
                    live.update(20, ROAD)
                    live.update(21, ROAD)
                    rows = live.result['cars'][-1]['samples']
                    self.assertEqual([r['x'] for r in rows], [155, 158, 208, 212, 216])
                    self.assertTrue(all(r['observed'] for r in rows))
                    image = ROAD.copy()
                    image[90:100, 211:229] = 225
                    live.update(22, image)
                    self.assertTrue(live.position(count - 1)['observed'])
                    self.assertAlmostEqual(rows[-1]['x'], 220, delta=1)
