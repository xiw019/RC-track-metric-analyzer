"""Attendance rules in capture seconds and preview coordinates."""

from __future__ import annotations

from dataclasses import dataclass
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

    def score(self, at, candidate):
        age = at - self.seen
        old = self.observation
        if self.uncertain or age > REJOIN or not .26 < candidate.size / old.size < 3.8:
            return None
        expected = tuple(x + v * min(age, .12) for x, v in zip(old.center, self.velocity))
        error = dist(expected, candidate.center)
        limit = min(160., max(18., old.size * .8) + age * (550 if self.hits > 1 else 1500))
        if error > limit:
            return None
        color = sum(abs(a - b) for a, b in zip(old.palette, candidate.palette)) / 2
        if color > .92 or (age > .25 and color > .55):
            return None
        return error / limit + color * .65 + min(age, 1) * .25

    def update(self, at, candidate):
        dt = at - self.seen
        self.velocity = tuple(.7 * (b - a) / dt + .3 * v for a, b, v in zip(
            self.observation.center, candidate.center, self.velocity))
        self.seen, self.observation = at, candidate
        self.hits += 1
        moved = dist(self.origin, candidate.center)
        if at - self.first >= CONFIRM and self.hits >= 6 and moved > max(18, candidate.size):
            self.confirmed = True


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
                       and key != other and other not in matched and abs(cost - score) < .12]
            if clashes:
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
            self.serial += 1
            self.tracks[self.serial] = Track(self.serial, at, at, candidate, candidate.center)
        return [car for car in self.tracks.values() if car.confirmed]
