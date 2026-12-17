"""Track selected cars on arriving frames and time provisional laps."""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..core.frame_reader import median_background
from ..core.hybrid_tracker import HybridSingleObjectTracker
from ..core.joint_tracker import JointTracker
from ..core.lap_detector import LapDetector
from ..core.motion_lock import MotionLock
from ..core.traffic import TrafficTracker
from ..web.services.tracking_samples import append_samples, sample


def inside(area):
    """A predicate for the marked track area, or None without one."""
    if not area:
        return None
    polygon = np.float32(area)
    return lambda point: cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0


def moving_boxes(image, background_images, area=None, limit=12) -> list[list[float]]:
    """Boxes around everything that moved, for choosing a car with one click."""
    background = median_background(background_images)
    change = cv2.absdiff(image, background).max(axis=2)
    mask = cv2.morphologyEx((change > 30).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    allowed = inside(area)
    height, width = mask.shape
    boxes = []
    for (x, y, w, h, count), center in list(zip(stats, centers))[1:]:
        if min(w, h) < 6 or max(w, h) > .12 * width or count < .25 * w * h or (allowed and not allowed(center)):
            continue
        left, top = max(0, x - 2), max(0, y - 2)
        boxes.append((count, [float(left), float(top), float(min(width, x + w + 2) - left),
                              float(min(height, y + h + 2) - top)]))
    return [box for _, box in sorted(boxes, key=lambda item: -item[0])[:limit]]


class LapClock:
    """Report each lap once while its samples are still arriving."""

    def __init__(self, finish):
        self.detector = LapDetector(*finish)
        self.tail = 0

    def laps(self, samples, times, fps) -> list[dict]:
        # A parked car would make this search grow without end.
        if len(samples) - self.tail > 120 * fps:
            self.tail = len(samples) - int(60 * fps)
        found = self.detector.detect_session_laps(samples[self.tail:], fps, world=False)
        laps = []
        for lap in found:
            # Frame positions become capture times, so dropped frames do not matter.
            start, end = np.interp([lap.start_time * fps, lap.end_time * fps], np.arange(len(times)), times)
            laps.append(dict(time=float(end - start), start=float(start), end=float(end),
                             estimated=bool(lap.estimated)))
        if found:
            # Keep the last crossing in view: it starts the next lap.
            at = found[-1].end_time * fps
            index = min(len(samples), self.tail + found[-1].traj_end_idx + 1) - 1
            seen = 0
            while index > self.tail:
                if samples[index]['observed'] and samples[index]['frame'] < at - 1e-6:
                    seen += 1
                    if seen == 2:
                        break
                index -= 1
            self.tail = index
        return laps


class LiveTracker:
    """The recorded-video trackers, fed one arriving frame at a time."""

    def __init__(self, first: int, image, background_images, cars, fps, finish, area=None):
        background = median_background(background_images)
        self.allowed = inside(area)
        boxes = [tuple(car['bbox']) for car in cars]
        if self.allowed and any(not self.allowed((x + w / 2, y + h / 2)) for x, y, w, h in boxes):
            raise ValueError('A selected car is outside the track area.')
        self.first, self.fps = first, fps
        self.joint = TrafficTracker.try_create(image, boxes, background, fps, self.allowed, True)
        if self.joint is None and len(boxes) > 1:
            self.joint = JointTracker(image, boxes, background, fps)
        self.motion = None if self.joint else MotionLock.try_create(image, boxes[0], background, fps)
        self.single = None if self.joint else (
            self.motion or HybridSingleObjectTracker(image, boxes[0], background))
        seeds = self.joint.initial_samples if self.joint else [self.single.initial_sample]
        self.result = {'cars': [dict(id=car['id'], name=car['name'], samples=[sample(seed, first)])
                                for car, seed in zip(cars, seeds)]}
        self.clocks = [LapClock(finish) for _ in cars]

    @property
    def engine(self) -> str:
        return ('traffic' if isinstance(self.joint, TrafficTracker) else 'joint' if self.joint
                else 'motion-lock' if self.motion else 'hybrid')

    def update(self, index: int, image):
        options = {'allowed': self.allowed} if self.allowed else {}
        elapsed = index - self.first
        rows = (self.joint.update(image, elapsed, **options) if self.joint
                else [self.single.update(image, elapsed, **options)])
        append_samples(self.result, rows, index, self.first, self.joint, self.motion)

    def new_laps(self, times) -> list[list[dict]]:
        return [clock.laps(car['samples'], times, self.fps)
                for car, clock in zip(self.result['cars'], self.clocks)]

    def position(self, car: int) -> dict | None:
        row = self.result['cars'][car]['samples'][-1]
        return dict(bbox=[round(float(v), 1) for v in row['bbox']], observed=bool(row['observed'])) \
            if row['state'] != 'lost' and all(map(math.isfinite, row['bbox'])) else None
