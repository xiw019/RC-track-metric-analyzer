"""Bounded visual evidence for one continuous outing."""

from __future__ import annotations

from math import dist, hypot
from statistics import median
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .practice import Observation, Track


def comparable(size: float, scale: float) -> bool:
    return .7 * scale <= size <= scale / .7


def profile(samples):
    return tuple(map(median, zip(*samples)))


class AppearanceMemory:
    """Balance near and distant views across four directions of travel."""

    def __init__(self):
        self._views: dict[tuple[int, int], list[Observation]] = {}

    def samples(self, scale: float, hue: int):
        return [(*obs.chroma, obs.palette[hue], obs.palette[9])
                for bucket in self._views.values() for obs in bucket
                if comparable(obs.size, scale)]

    def observe(self, track: Track, detections: list[Observation]):
        # Use the existing sampling cadence. Ignore crossings and split boxes.
        if not track.confirmed or track.uncertain or track.trail[-1][0] != track.seen:
            return
        obs = track.observation
        if obs.chroma is None or len(obs.palette) != 11:
            return
        vx, vy = track.velocity
        if hypot(vx, vy) < obs.size:
            return
        if any(other is not obs and dist(obs.center, other.center) < obs.size + other.size
               for other in detections):
            return

        direction = int(vx < 0) if abs(vx) >= abs(vy) else 2 + int(vy < 0)
        size = 0 if obs.size < 20 else 1 if obs.size < 36 else 2
        bucket = self._views.setdefault((size, direction), [])
        if bucket:
            # Preserve the first view as an anchor against gradual drift.
            anchor = bucket[0]
            if (dist(obs.chroma, anchor.chroma) > .14
                    or dist(obs.palette, anchor.palette) > .55):
                return
            if len(bucket) == 12:
                del bucket[1]
        bucket.append(obs)
