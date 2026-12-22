"""Bounded visual evidence for one continuous outing."""

from __future__ import annotations

from math import dist, hypot
from statistics import median
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .practice import Observation, Track

_BODY_WINDOW = 15
_BODY_SAMPLES = 9
_BODY_HISTORY = 12
_BODY_ERROR = .17
_BODY_MARGIN = .08
_BODY_VOTE = .025


def comparable(size: float, scale: float) -> bool:
    return .7 * scale <= size <= scale / .7


def _route_radius(size: float) -> float:
    return max(40, size * 1.6)


def near_route(old: Observation, observation: Observation) -> bool:
    return dist(observation.center, old.center) <= _route_radius(old.size)


def profile(samples):
    return tuple(map(median, zip(*samples)))


def _clear_winner(errors, max_error, margin) -> int | None:
    ranking = sorted((error, i) for i, error in enumerate(errors))
    if len(ranking) < 2:
        return None
    error, index = ranking[0]
    if error > max_error or ranking[1][0] - error < margin:
        return None
    return index


def _profile_match(samples, models, *, max_error, margin, vote_margin) -> int | None:
    """Return the winning model index only if individual views also agree."""
    query = profile(samples)
    index = _clear_winner((dist(query, model) for model in models), max_error, margin)
    if index is None:
        return None
    # The same views must beat every rival, even after a crossing.
    winner = models[index]
    rivals = models[:index] + models[index + 1:]
    votes = sum(dist(view, winner) + vote_margin < min(dist(view, rival) for rival in rivals)
                for view in samples)
    return index if votes * 3 >= 2 * len(samples) else None


def livery_match(incoming: Track, prior: list[Track], hue: int,
                 memories: dict[int, AppearanceMemory] | None = None, *,
                 trusted_only: bool = False) -> Track | None:
    """Compare paint and white coverage at similar apparent sizes."""
    if len(prior) not in (2, 3):
        return None
    scale = median(o.size for _, o in incoming.trail)

    def views(track):
        return [(*o.chroma, o.palette[hue], o.palette[9]) for _, o in track.trail
                if o.chroma and len(o.palette) == 11 and comparable(o.size, scale)]

    samples = views(incoming)
    if len(samples) < 7:
        return None
    histories = [] if trusted_only else [views(car) for car in prior]
    if trusted_only or any(len(history) < 7 for history in histories):
        # Compare all cars on equal terms when a recent track lacks this scale.
        if not memories or any(car.key not in memories for car in prior):
            return None
        histories = [memories[car.key].samples(scale, hue) for car in prior]
        if any(len(history) < 7 for history in histories):
            return None
    models = [profile(history) for history in histories]
    index = _profile_match(samples, models, max_error=.2, margin=.15, vote_margin=.05)
    return prior[index] if index is not None else None


def body_view(obs: Observation) -> tuple[float, ...] | None:
    if obs.markings is None or obs.chroma is None or len(obs.palette) != 11:
        return None
    whole, center = obs.markings
    return (2 * obs.chroma[0], 2 * obs.chroma[1], obs.palette[9],
            (whole + center) / 2, center - whole)


def _body_views(track: Track):
    return [view for _, obs in track.trail if (view := body_view(obs)) is not None]


def body_match(incoming: Track, roster: list[Track]) -> int | None:
    """Compare a sequence with per-car prototypes, including visible competitors."""
    views = _body_views(incoming)[-_BODY_WINDOW:]
    if len(views) < _BODY_SAMPLES:
        return None
    models = []
    for prior in roster:
        history = _body_views(prior)
        if len(history) < _BODY_HISTORY:
            return None
        models.append(profile(history))
    index = _profile_match(views, models, max_error=_BODY_ERROR, margin=_BODY_MARGIN, vote_margin=_BODY_VOTE)
    return roster[index].key if index is not None else None


def _local_history(track: Track):
    """Compute each box's geometry once for all queries in the window."""
    for at, obs in track.trail:
        view = body_view(obs)
        if view is not None:
            size = obs.size
            yield at, obs.center, size, _route_radius(size), view


def _nearest_body(center, scale, history):
    # Keep the earlier sample on a distance tie. Paint must never break it.
    nearest, best = None, float("inf")
    for at, point, size, radius, view in history:
        if not comparable(size, scale):
            continue
        delta = dist(center, point)
        if delta <= radius and delta < best:
            nearest, best = (at, view), delta
    return nearest


def local_body_match(incoming: Track, roster: list[Track]) -> int | None:
    """Compare all rivals on the same stretches of track under similar lighting."""
    if len(roster) < 2 or len(incoming.trail) < _BODY_SAMPLES:
        return None
    histories = [list(_local_history(car)) for car in roster]
    if any(len(history) < _BODY_HISTORY for history in histories):
        return None
    rows = []
    for at, obs in list(incoming.trail)[-_BODY_WINDOW:]:
        view = body_view(obs)
        if view is None:
            continue
        center, size = obs.center, obs.size
        matches = [_nearest_body(center, size, history) for history in histories]
        if None not in matches:
            rows.append((at, [(dist(view, old), t) for t, old in matches]))
    if len(rows) < _BODY_SAMPLES or rows[-1][0] != incoming.trail[-1][0]:
        return None
    errors = (median(row[i][0] for _, row in rows) for i in range(len(roster)))
    index = _clear_winner(errors, _BODY_ERROR, _BODY_MARGIN)
    if index is None:
        return None
    wins = [(at, row[index][1]) for at, row in rows
            if row[index][0] + _BODY_VOTE < min(e for i, (e, _) in enumerate(row) if i != index)]
    if len(wins) * 3 < 2 * len(rows) or wins[-1][0] != rows[-1][0]:
        return None
    # Passing one historic box repeatedly is not independent support.
    return roster[index].key if len({t for _, t in wins}) >= 6 else None


def paired_body_match(prior: list[Track], arrivals: list[Track]) -> dict[int, int]:
    """Cancel a shared lighting shift only for two independently separated bodies."""
    histories = [_body_views(t) for t in prior]
    samples = [_body_views(t)[-_BODY_WINDOW:] for t in arrivals]
    if min(map(len, histories)) < _BODY_HISTORY or min(map(len, samples)) < _BODY_SAMPLES:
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
        self.second_at = None

    def confirm(self, at: float, winner: int | None) -> bool:
        if winner is None or self.winner != winner or self.last is None or at - self.last > .25:
            self.votes = 0
            self.second_at = None
        if winner is not None and (self.last != at or self.winner != winner):
            self.votes += 1
            if self.votes == 2:
                self.second_at = at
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
