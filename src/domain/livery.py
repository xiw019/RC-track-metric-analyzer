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


def _body_views(track: Track):
    for _, obs in track.trail:
        if obs.markings is not None and obs.chroma is not None and len(obs.palette) == 11:
            whole, center = obs.markings
            yield (2 * obs.chroma[0], 2 * obs.chroma[1], obs.palette[9],
                   (whole + center) / 2, center - whole)


def body_match(incoming: Track, roster: list[Track]) -> int | None:
    """Compare a sequence with per-car prototypes, including visible competitors."""
    views = list(_body_views(incoming))[-15:]
    if len(views) < 9:
        return None
    query = profile(views)
    models = []
    for prior in roster:
        history = list(_body_views(prior))
        if len(history) < 12:
            return None
        model = profile(history)
        models.append((dist(query, model), prior.key, model))
    models.sort()
    if len(models) < 2:
        return None
    error, key, winner = models[0]
    if error > .17 or models[1][0] - error < .08:
        return None
    # Averages can hide a mixture of two bodies. Require individual support.
    votes = sum(dist(view, winner) + .025 < min(dist(view, other) for _, _, other in models[1:])
                for view in views)
    return key if votes * 3 >= 2 * len(views) else None


def paired_body_match(prior: list[Track], arrivals: list[Track]) -> dict[int, int]:
    """Cancel a shared lighting shift only for two independently separated bodies."""
    histories = [list(_body_views(t)) for t in prior]
    samples = [list(_body_views(t))[-15:] for t in arrivals]
    if min(map(len, histories)) < 12 or min(map(len, samples)) < 9:
        return {}
    left, right = map(profile, histories)
    a, b = map(profile, samples)
    if dist(left, right) < .16 or dist(a, b) < .12:
        return {}
    if dist(a, left) + dist(b, right) > dist(a, right) + dist(b, left):
        left, right = right, left
        prior = prior[::-1]
    if max(dist(a, left), dist(b, right)) > .32:
        return {}
    # Both views must drift together. Check the projected order independently
    # in alternating samples so a close pass cannot win on the overall average alone.
    axis = [x - y for x, y in zip(left, right)]
    if dist(axis, [x - y for x, y in zip(a, b)]) > .2:
        return {}
    for half in (slice(None, None, 2), slice(1, None, 2)):
        first, second = (profile(group[half]) for group in samples)
        projection = sum((x - y) * v for x, y, v in zip(first, second, axis))
        if projection < .07 * dist(left, right):
            return {}
    return {car.key: old.key for car, old in zip(arrivals, prior)}


class ReturnConfidence:
    """Count distinct sampled views supporting the same provisional match."""

    def __init__(self):
        self.winner = None
        self.last = None
        self.votes = 0

    def confirm(self, at: float, winner: int | None) -> bool:
        if winner is None or self.winner != winner or self.last is None or at - self.last > .25:
            self.votes = 0
        if winner is not None and (self.last != at or self.winner != winner):
            self.votes += 1
        self.last, self.winner = at, winner
        return self.votes >= 3


class AppearanceMemory:
    """Balance near and distant views across four directions of travel."""

    def __init__(self):
        self.resumed = False
        self._consistent = 0
        self._last_sample = None
        self._views: dict[tuple[int, int], list[Observation]] = {}

    def samples(self, scale: float, hue: int):
        return [(*obs.chroma, obs.palette[hue], obs.palette[9])
                for bucket in self._views.values() for obs in bucket
                if comparable(obs.size, scale)]

    def resume(self):
        """Keep the gallery frozen until an independent sequence agrees."""
        self.resumed = True
        self._consistent = 0

    def _agrees(self, obs: Observation) -> bool:
        return sum(comparable(view.size, obs.size) and dist(view.chroma, obs.chroma) <= .08
                   and dist(view.palette, obs.palette) <= .22
                   for bucket in self._views.values() for view in bucket) >= 3

    def observe(self, track: Track, detections: list[Observation]):
        # Use the existing sampling cadence. Ignore crossings and split boxes.
        if not track.confirmed or track.uncertain:
            self._consistent = 0
            return
        if track.trail[-1][0] != track.seen or track.seen == self._last_sample:
            return
        if self._last_sample is not None and track.seen - self._last_sample > .25:
            self._consistent = 0
        self._last_sample = track.seen
        obs = track.observation
        vx, vy = track.velocity
        if (obs.chroma is None or len(obs.palette) != 11 or hypot(vx, vy) < obs.size
                or any(other is not obs and dist(obs.center, other.center) < obs.size + other.size
                       for other in detections)):
            self._consistent = 0
            return
        if self.resumed:
            if not self._agrees(obs):
                self._consistent = 0
                return
            if self._consistent < 3:
                self._consistent += 1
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
