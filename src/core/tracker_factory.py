"""Adapt recording and live trackers to one source-frame contract."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from .hybrid_tracker import HybridSingleObjectTracker, HybridTrackSample
from .joint_tracker import JointTracker, MotionIMM
from .motion_lock import MotionLock
from .tracking_samples import append_samples, sample
from .traffic import TrafficTracker

# Both motion resets use one starting point and three subsequent observations.
REJOIN_POINTS = 4
# Selection index, source-frame path, current image, elapsed tracker index.
Rejoin = Callable[[int, list, object, int], None]


class Tracker(Protocol):
    engine: str
    prepare: Callable | None
    rejoin: Rejoin | None

    def initial_cars(self, cars, first: int) -> list[dict]: ...
    def advance(self, result, index: int, first: int, image, **options) -> None: ...
    def association(self) -> dict | None: ...


@dataclass(slots=True)
class _Adapter:
    engine: str
    _seeds: Sequence[HybridTrackSample]
    advance: Callable
    prepare: Callable | None = None
    rejoin: Rejoin | None = None
    _stats: Callable[[], dict] | None = None

    def initial_cars(self, cars, first):
        return [dict(id=car['id'], name=car['name'], samples=[sample(seed, first)])
                for car, seed in zip(cars, self._seeds, strict=True)]

    def association(self):
        return self._stats() if self._stats else None


def _single(engine, tracker, *, confirms=False):
    def advance(result, index, first, image, **options):
        row = tracker.update(image, index - first, **options)
        append_samples(result, (row,), index, first, None, tracker.confirmed if confirms else None)

    return _Adapter(engine, (tracker.initial_sample,), advance)


def _group(engine, tracker, *, stats, rejoin, prepare=None):
    def advance(result, index, first, image, **options):
        rows = tracker.update(image, index - first, **options)
        append_samples(result, rows, index, first, tracker, None)

    return _Adapter(engine, tracker.initial_samples, advance, prepare, rejoin, stats)


def _association(tracker, appearance):
    stats = dict(high=tracker.high_matches, low=tracker.low_matches)
    if reid := tracker.reid_stats:
        stats['reid'] = reid
    if appearance is not None:
        stats['appearance_status'] = appearance
        if appearance == 'active':
            stats['appearance_returns'] = tracker.returns
    return stats


def _traffic_stats(tracker):
    stats = _association(tracker, tracker.appearance_status if len(tracker.initial_samples) > 1 else None)
    stats['merges'] = [tracker.merges, tracker.releases]
    return stats


def _restore(car, path, elapsed):
    _, point, box = path[-1]
    car.last, car.last_t, car.box = point, elapsed, tuple(map(float, box))
    car.size, car.pending, car.streak = max(box[2:]), None, 0


def _traffic_return(tracker, i, path, image, elapsed):
    car = tracker.cars[i]
    (t0, old, _), (t, point, _) = path[-REJOIN_POINTS], path[-1]
    _restore(car, path, elapsed)
    car.velocity = tuple((p - q) / (t - t0) for p, q in zip(point, old))
    car.merged, car.blocked_until = None, -1


def _joint_return(tracker, fps, i, path, image, elapsed):
    car = tracker.cars[i]
    settled = elapsed - car.last_t == 1
    _restore(car, path, elapsed)
    # A held car needs a fresh local tracker only every ten frames.
    if settled and elapsed % 10:
        car.motion.correct(car.last)
        return
    car.motion = MotionIMM(path[-REJOIN_POINTS][1], car.size, fps)
    for _, step, _ in path[1 - REJOIN_POINTS:]:
        car.motion.predict()
        car.motion.correct(step)
    car.seed_tracker(image, car.box, elapsed)


def create_tracker(image, boxes, background, fps, allowed=None, *, learn_appearance, frame_count=None) -> Tracker:
    traffic = TrafficTracker.try_create(image, boxes, background, fps, allowed, learn_appearance,
                                        frame_count=frame_count)
    if traffic is not None:
        return _group('traffic', traffic, prepare=traffic.foreground.prepare,
                      stats=partial(_traffic_stats, traffic), rejoin=partial(_traffic_return, traffic))
    if len(boxes) > 1:
        joint = JointTracker(image, boxes, background, fps)
        appearance = 'unavailable' if learn_appearance else 'off'
        return _group('joint', joint, stats=partial(_association, joint, appearance),
                      rejoin=partial(_joint_return, joint, fps))
    motion = MotionLock.try_create(image, boxes[0], background, fps)
    if motion is not None:
        return _single('motion-lock', motion, confirms=True)
    return _single('hybrid', HybridSingleObjectTracker(image, boxes[0], background))
