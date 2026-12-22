"""Select and advance the same tracking engines for a recording or a live frame."""
from __future__ import annotations

from dataclasses import dataclass

from .hybrid_tracker import HybridSingleObjectTracker
from .joint_tracker import JointTracker
from .motion_lock import MotionLock
from .tracking_samples import append_samples, sample
from .traffic import TrafficTracker


@dataclass(frozen=True)
class Tracker:
    engine: str
    backend: TrafficTracker | JointTracker | MotionLock | HybridSingleObjectTracker

    @property
    def joint(self):
        return self.backend if self.engine in ('traffic', 'joint') else None

    @property
    def prepare(self):
        return self.backend.foreground.prepare if self.engine == 'traffic' else None

    def initial_cars(self, cars, first):
        seeds = self.backend.initial_samples if self.joint else [self.backend.initial_sample]
        return [dict(id=car['id'], name=car['name'], samples=[sample(seed, first)])
                for car, seed in zip(cars, seeds, strict=True)]

    def advance(self, result, index, first, image, **options):
        rows = self.backend.update(image, index - first, **options)
        motion = self.backend if self.engine == 'motion-lock' else None
        append_samples(result, rows if self.joint else [rows], index, first, self.joint, motion)


def create_tracker(image, boxes, background, fps, allowed=None, *, learn_appearance, frame_count=None):
    traffic = TrafficTracker.try_create(image, boxes, background, fps, allowed, learn_appearance,
                                        frame_count=frame_count)
    if traffic is not None:
        return Tracker('traffic', traffic)
    if len(boxes) > 1:
        return Tracker('joint', JointTracker(image, boxes, background, fps))
    motion = MotionLock.try_create(image, boxes[0], background, fps)
    if motion is not None:
        return Tracker('motion-lock', motion)
    return Tracker('hybrid', HybridSingleObjectTracker(image, boxes[0], background))
