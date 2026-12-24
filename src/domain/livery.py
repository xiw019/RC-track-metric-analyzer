"""Bounded visual evidence for one continuous outing."""

from __future__ import annotations

from math import dist, hypot, sqrt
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
_ANCHOR_SAMPLES = 3
_PAINT_SAMPLES = 7
_PAINT_ERROR = .2
_PAINT_MARGIN = .15
_PAINT_VOTE = .05


def neutral_tone(tone: tuple[float, float] | None) -> bool:
    """Missing colour evidence cannot establish a neutral body."""
    return tone is not None and hypot(*tone) < .075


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


def _paint(obs: Observation, hue: int):
    return (*obs.chroma, obs.palette[hue], obs.palette[9])


def _paint_match(samples, models):
    return _profile_match(samples, models, max_error=_PAINT_ERROR, margin=_PAINT_MARGIN,
                          vote_margin=_PAINT_VOTE)


def _paint_vote(view, models):
    return _clear_winner((dist(view, model) for model in models), _PAINT_ERROR, _PAINT_VOTE)


def _short_pair_match(incoming, prior, hue, memories, scale, samples, models):
    """Resolve a narrow track margin only with independent gallery and body support."""
    latest = incoming.trail[-1][1]
    if not latest.chroma or len(latest.palette) != 11:
        return None
    index = _paint_vote(profile(samples), models)
    current = _paint(latest, hue)
    if index is None or _paint_vote(current, models) != index:
        return None
    if not memories or any(car.key not in memories for car in prior):
        return None
    isolated = [memories[car.key].samples(scale, hue) for car in prior]
    if any(len(group) < _PAINT_SAMPLES for group in isolated):
        return None
    anchors = [profile(group) for group in isolated]
    if _paint_match(samples, anchors) != index or _paint_vote(current, anchors) != index:
        return None
    return index if body_match(incoming, prior) == prior[index].key else None


def _separated_match(samples, latest, galleries, isolated, scale, hue):
    """Fill a scale gap only when nearby views and the full gallery agree."""
    if not latest.chroma or len(latest.palette) != 11 or any(not g.has_anchor for g in galleries):
        return None
    histories = [g.separated_samples(scale, hue) for g in galleries]
    if any(len(history) < _PAINT_SAMPLES for history in histories):
        return None
    query = profile(samples)
    models = [profile(sorted(history, key=lambda view: dist(view, query))[:_PAINT_SAMPLES])
              for history in histories]
    index = _paint_match(samples, models)
    if index is None:
        return None
    errors = [dist(query, profile(history)) for history in histories]
    if errors[index] + _PAINT_MARGIN > errors[1 - index]:
        return None
    # Even a partial set of isolated views can veto a choice, never make one.
    if any(len(group) >= _ANCHOR_SAMPLES for group in isolated):
        anchors = [profile(group) if len(group) >= _ANCHOR_SAMPLES else model
                   for group, model in zip(isolated, models)]
        if _paint_match(samples, anchors) != index:
            return None
    # A new sample can fall outside the median scale. It must still earn its vote.
    fresh = _paint_vote(_paint(latest, hue), models)
    return index if fresh == index else None


def livery_match(incoming: Track, prior: list[Track], hue: int,
                 memories: dict[int, AppearanceMemory] | None = None, *,
                 trusted_only: bool = False, allow_separated: bool = False,
                 short_pair: bool = False) -> Track | None:
    """Compare paint and white coverage at similar apparent sizes."""
    if len(prior) not in (2, 3):
        return None
    scale = median(o.size for _, o in incoming.trail)

    def views(track):
        return [_paint(o, hue) for _, o in track.trail
                if o.chroma and len(o.palette) == 11 and comparable(o.size, scale)]

    samples = views(incoming)
    if len(samples) < _PAINT_SAMPLES:
        return None
    galleries = []
    histories = [] if trusted_only else [views(car) for car in prior]
    if not histories or any(len(history) < _PAINT_SAMPLES for history in histories):
        # Compare all cars on equal terms when a recent track lacks this scale.
        if not memories or any(car.key not in memories for car in prior):
            return None
        galleries = [memories[car.key] for car in prior]
        histories = [g.samples(scale, hue) for g in galleries]
    if all(len(history) >= _PAINT_SAMPLES for history in histories):
        models = [profile(history) for history in histories]
        index = _paint_match(samples, models)
        if index is None and short_pair and len(prior) == 2 and not galleries:
            index = _short_pair_match(incoming, prior, hue, memories, scale, samples, models)
    elif allow_separated and trusted_only and len(prior) == 2:
        index = _separated_match(samples, incoming.trail[-1][1], galleries, histories, scale, hue)
    else:
        return None
    return prior[index] if index is not None else None


def body_view(obs: Observation) -> tuple[float, ...] | None:
    if obs.markings is None or obs.chroma is None or len(obs.palette) != 11:
        return None
    whole, center = obs.markings
    return (2 * obs.chroma[0], 2 * obs.chroma[1], obs.palette[9],
            (whole + center) / 2, center - whole)


def separate_neighbour(sample: Observation, other: Observation) -> bool:
    """A smaller coloured car has a distinct box beside the returning shell."""
    return (sample.chroma is not None and other.chroma is not None and hypot(*other.chroma) >= .25
            and other.size < sample.size and dist(sample.center, other.center) <= sample.size
            and _separated(sample, other))


def _split_scale(old: Observation, sample: Observation, visible: tuple[Observation, ...]) -> bool:
    """A short box beside a distinct car can still have the expected foreground scale."""
    if (sample.size >= old.size or not neutral_tone(sample.chroma)
            or old.contour_area is None or old.contour_area <= 0
            or sample.contour_area is None or sample.contour_area <= 0
            or not comparable(min(old.box[2:]), min(sample.box[2:]))
            or not comparable(sqrt(old.contour_area), sqrt(sample.contour_area))):
        return False
    return any(separate_neighbour(sample, other) for other in visible)


def matches_route_view(old: Observation, sample: Observation, visible: tuple[Observation, ...] = ()) -> bool:
    """Compare body markings at the same scale and point on a previous pass."""
    if not near_route(old, sample):
        return False
    if not comparable(old.size, sample.size) and not _split_scale(old, sample, visible):
        return False
    prior, current = body_view(old), body_view(sample)
    return prior is not None and current is not None and dist(prior, current) <= _BODY_ERROR


def _body_views(track: Track):
    return [view for _, obs in track.trail if (view := body_view(obs)) is not None]


def body_match(incoming: Track, roster: list[Track], *, require_current=False) -> int | None:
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
    if index is not None and require_current:
        current = body_view(incoming.observation)
        if current is None or _clear_winner((dist(current, m) for m in models), _BODY_ERROR, _BODY_VOTE) != index:
            return None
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


def _separated(obs: Observation, other: Observation) -> bool:
    if not other.chroma or dist(obs.chroma, other.chroma) <= .10:
        return False
    dx, dy = (max(0., abs(a - b) - (w + v) / 2)
              for a, b, w, v in zip(obs.center, other.center, obs.box[2:], other.box[2:]))
    return hypot(dx, dy) >= .15 * min(obs.size, other.size)


class AppearanceMemory:
    """Balance near and distant views across four directions of travel."""

    def __init__(self):
        self.resumed = False
        self._consistent = 0
        self._last_sample = None
        self._views: dict[tuple[int, int], list[Observation]] = {}
        self._separated: dict[tuple[int, int], list[Observation]] = {}

    @property
    def has_anchor(self) -> bool:
        return sum(map(len, self._views.values())) >= _ANCHOR_SAMPLES

    def samples(self, scale: float, hue: int):
        return self._samples(self._views, scale, hue)

    def separated_samples(self, scale: float, hue: int):
        return self._samples(self._separated, scale, hue)

    @staticmethod
    def _samples(views, scale, hue):
        return [_paint(obs, hue) for bucket in views.values() for obs in bucket if comparable(obs.size, scale)]

    def resume(self):
        """Keep the gallery frozen until an independent sequence agrees."""
        self.resumed = True
        self._consistent = 0

    def _agrees(self, obs: Observation) -> bool:
        return sum(comparable(view.size, obs.size) and dist(view.chroma, obs.chroma) <= .08
                   and dist(view.palette, obs.palette) <= .22
                   for bucket in self._views.values() for view in bucket) >= _ANCHOR_SAMPLES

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
        if obs.chroma is None or len(obs.palette) != 11 or hypot(vx, vy) < obs.size:
            self._consistent = 0
            return
        nearby = [other for other in detections if other is not obs
                  and dist(obs.center, other.center) < obs.size + other.size]
        # Freeze this independent gallery permanently on the first return.
        if not self.resumed and all(_separated(obs, other) for other in nearby):
            self._remember(self._separated, obs, vx, vy)
        if nearby:
            self._consistent = 0
            return
        if self.resumed:
            if not self._agrees(obs):
                self._consistent = 0
                return
            if self._consistent < 3:
                self._consistent += 1
                return

        self._remember(self._views, obs, vx, vy)

    @staticmethod
    def _remember(views, obs, vx, vy):
        direction = int(vx < 0) if abs(vx) >= abs(vy) else 2 + int(vy < 0)
        size = 0 if obs.size < 20 else 1 if obs.size < 36 else 2
        bucket = views.setdefault((size, direction), [])
        if bucket:
            # Preserve the first view as an anchor against gradual drift.
            anchor = bucket[0]
            if (dist(obs.chroma, anchor.chroma) > .14
                    or dist(obs.palette, anchor.palette) > .55):
                return
            if len(bucket) == 12:
                del bucket[1]
        bucket.append(obs)
