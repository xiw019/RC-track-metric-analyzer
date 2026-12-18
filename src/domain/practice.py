"""Attendance rules in capture seconds and preview coordinates."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import dist, hypot

CONFIRM = 1.
REJOIN = 2.
ABSENCE = 20.
MAX_CARS = 12


@dataclass(frozen=True)
class Observation:
    box: tuple[float, float, float, float]
    palette: tuple[float, ...] = ()

    @property
    def center(self):
        x, y, w, h = self.box
        return x + w / 2, y + h / 2

    @property
    def size(self):
        return hypot(*self.box[2:])


@dataclass
class Track:
    key: int
    first: float
    seen: float
    observation: Observation
    origin: tuple[float, float]
    velocity: tuple[float, float] = (0., 0.)
    hits: int = 1
    confirmed: bool = False
    uncertain: bool = False
    signature: tuple[float, ...] = ()
    paint: int | None = None
    initial: Observation = field(init=False)
    trail: deque = field(default_factory=lambda: deque(maxlen=360), repr=False)

    def __post_init__(self):
        self.initial = self.observation
        self.trail.append((self.first, self.initial))

    def score(self, at, candidate):
        age = at - self.seen
        old = self.observation
        if self.uncertain or age > REJOIN or not .26 < candidate.size / old.size < 3.8:
            return None
        expected = tuple(x + v * min(age, .12) for x, v in zip(old.center, self.velocity))
        error = dist(expected, candidate.center)
        limit = min(160., max(18., old.size * .8) + age * (550 if self.hits > 1 else 1500))
        evidence = candidate.palette[:8]
        pigment = max(evidence, default=0)
        hue = evidence.index(pigment) if pigment > .16 else None
        distinct = self.paint is not None and self.paint == hue
        if self.paint is not None and hue is not None and self.paint != hue and pigment > .25:
            return None
        if error > limit and not (distinct and error < min(200, 30 + 1300 * age)):
            return None
        color = sum(abs(a - b) for a, b in zip(old.palette, candidate.palette)) / 2
        if not distinct and (color > .95 or (age > .25 and color > .55)):
            return None
        paint = sum(abs(a - b) for a, b in zip(self.signature[:8], candidate.palette[:8]))
        base = error / limit + color * .24 + paint * .52 + min(age * 4, 1) * .75
        if distinct:
            base = base * .55 - .25
        return base + (.6 if not self.confirmed else 0)

    def update(self, at, candidate):
        dt = at - self.seen
        self.velocity = tuple(.7 * (b - a) / dt + .3 * v for a, b, v in zip(
            self.observation.center, candidate.center, self.velocity))
        self.signature = tuple(.9 * a + .1 * b for a, b in zip(
            self.signature or candidate.palette, candidate.palette))
        if self.paint is not None and (not self.signature or self.signature[self.paint] < .04):
            self.paint = None
        if self.paint is None and self.hits > 6 and max(self.signature[:8], default=0) > .21:
            self.paint = self.signature.index(max(self.signature[:8]))
        if at - self.trail[-1][0] >= .075:
            self.trail.append((at, candidate))
        self.seen, self.observation = at, candidate
        self.hits += 1
        moved = dist(self.origin, candidate.center)
        if at - self.first >= CONFIRM and self.hits >= 6 and moved > max(18, candidate.size):
            self.confirmed = True


def follows_route(previous: Track, incoming: Track) -> bool:
    """Compare a moving sequence against prior travel in the same direction."""
    if not incoming.confirmed or len(incoming.trail) < 7 or len(previous.trail) < 30:
        return False
    samples = list(incoming.trail)[-12:]
    if max(dist(samples[0][1].center, obs.center) for _, obs in samples) < 60:
        return False
    prior = list(previous.trail)
    for index, (start, anchor) in enumerate(prior):
        if dist(anchor.center, samples[0][1].center) > 90:
            continue
        hits = 0
        direction = 0.
        last = index - 1
        last_point = None
        for t, observation in samples:
            elapsed = t - samples[0][0]
            # Keep correspondences ordered and tolerate small pace changes.
            for n in range(last + 1, min(len(prior), index + 18)):
                old_at, old = prior[n]
                delta = old_at - start - elapsed
                if delta > .24:
                    break
                if delta < -.24 or dist(observation.center, old.center) > max(40, old.size * 1.6):
                    continue
                if not .55 <= observation.size / old.size <= 1.8:
                    continue
                if not observation.palette or len(observation.palette) != len(old.palette):
                    continue
                if sum(abs(a - b) for a, b in zip(observation.palette, old.palette)) > .65:
                    continue
                if last_point is not None:
                    direction += sum((x - a) * (y - b) for x, a, y, b in zip(
                        observation.center, last_point, old.center, prior[last][1].center))
                last_point = observation.center
                hits += 1
                last = n
                break
        if hits >= .7 * len(samples) and direction > 0:
            return True
    return False


def possible_return(previous: Track, incoming: Track, *, crowded: bool) -> bool:
    """Compare the beginning of a new observation track with the last known box."""
    gap = incoming.first - previous.seen
    if not 0 < gap < ABSENCE:
        return False
    if previous.paint is not None and incoming.paint is not None and previous.paint != incoming.paint:
        return False
    if not crowded and gap > REJOIN and not previous.uncertain and follows_route(previous, incoming):
        return True
    before, after = previous.observation, incoming.initial
    if not .65 <= after.size / before.size <= 1.55:
        return False
    # A car can be well away from the point of reappearance by confirmation.
    radius = (2.5 if crowded else 5) * max(before.size, after.size)
    if dist(before.center, after.center) > min(160., max(25., radius)):
        return False
    left = previous.signature or before.palette
    right = incoming.signature or after.palette
    if not left or len(left) != len(right):
        return False
    return sum(abs(a - b) for a, b in zip(left, right)) / 2 <= (.2 if crowded else .32)


def resolve_returns(open_tracks: dict[int, Track], candidates: dict[int, Track]):
    """Link only reciprocal unique matches, including rivals still being confirmed."""
    links = {}
    review = set()
    options = {}
    contenders = {}
    crowded = len(open_tracks) > 1 or sum(car.confirmed for car in candidates.values()) > 1
    for key, incoming in candidates.items():
        for old, previous in open_tracks.items():
            if possible_return(previous, incoming, crowded=crowded):
                options.setdefault(key, []).append(old)
                contenders.setdefault(old, []).append(key)
    for key, choices in options.items():
        old = choices[0]
        if len(choices) == 1 and len(contenders[old]) == 1 and not open_tracks[old].uncertain:
            links[key] = old
        else:
            review.add(key)
    return links, review


class Attendance:
    """Track temporary identities. Do not turn a missed detection into a passage."""

    def __init__(self):
        self.tracks: dict[int, Track] = {}
        self.serial = 0
        self.last = None

    def update(self, at: float, candidates: list[Observation]) -> list[Track]:
        if self.last is not None and at <= self.last:
            raise ValueError('Capture time must advance.')
        self.last = at
        for key, car in list(self.tracks.items()):
            age = at - car.seen
            if age >= ABSENCE or (not car.confirmed and (age > .25 or at - car.first > 3)):
                del self.tracks[key]

        choices = []
        for key, car in self.tracks.items():
            for i, candidate in enumerate(candidates):
                score = car.score(at, candidate)
                if score is not None:
                    choices.append((score, key, i))
        used, matched = set(), set()
        for score, key, i in sorted(choices):
            if key in matched or i in used:
                continue
            # With indistinguishable competitors prefer a fresh track to an ID swap.
            clashes = [other for cost, other, j in choices
                       if self.tracks[key].confirmed and self.tracks[other].confirmed and i == j
                       and self.tracks[key].paint == self.tracks[other].paint
                       and sum(abs(a - b) for a, b in zip(self.tracks[key].signature,
                                                         self.tracks[other].signature)) < .2
                       and key != other and other not in matched and abs(cost - score) < .065
                       and at - self.tracks[other].seen < .2 and at - self.tracks[key].seen < .2]
            if clashes and not any(j != i and j not in used and other in clashes and cost < score + .15
                                   for cost, other, j in choices):
                for k in [key, *clashes]:
                    self.tracks[k].uncertain = True
                    matched.add(k)
                used.add(i)
                continue
            car = self.tracks[key]
            if not car.uncertain:
                car.update(at, candidates[i])
                used.add(i)
            matched.add(key)

        for i, candidate in enumerate(candidates):
            if i in used or len(self.tracks) >= MAX_CARS * 2:
                continue
            # Split bodywork often produces a second small box for a few frames.
            if any(car.seen == at and dist(car.observation.center, candidate.center)
                   < max(18, .7 * (car.observation.size + candidate.size)) for car in self.tracks.values()):
                continue
            self.serial += 1
            self.tracks[self.serial] = Track(self.serial, at, at, candidate, candidate.center)
        return [car for car in self.tracks.values() if car.confirmed]


class Gate:
    """Accept observed passages through a finite line, once per circuit."""

    def __init__(self, finish):
        self.a, b = finish
        self.dx, self.dy = b[0] - self.a[0], b[1] - self.a[1]
        self.previous = None
        self.start = None
        self.direction = None
        self.away = False

    def observe(self, at, point):
        x, y = point[0] - self.a[0], point[1] - self.a[1]
        side = x * self.dy - y * self.dx
        previous = self.previous
        self.previous = (at, point, side)
        if not previous:
            return
        t, old, before = previous
        if at - t > .4 or dist(old, point) > min(380, 25 + 2600 * (at - t)):
            self.start = None
            return
        if abs(side) > 45 * hypot(self.dx, self.dy):
            self.away = True
        if not (before < 0 <= side or before > 0 >= side):
            return
        fraction = before / (before - side)
        px = old[0] + fraction * (point[0] - old[0]) - self.a[0]
        py = old[1] + fraction * (point[1] - old[1]) - self.a[1]
        if not 0 <= px * self.dx + py * self.dy <= self.dx ** 2 + self.dy ** 2:
            return
        direction = before < 0
        if self.direction is not None and direction != self.direction:
            if self.away:
                self.start = None
            return
        passed = t + fraction * (at - t)
        if self.start is not None and (not self.away or passed - self.start < 1):
            return
        start, self.start = self.start, passed
        self.away = False
        self.direction = direction
        if start is not None:
            return passed, passed - start
