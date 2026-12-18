"""Relate attendance and independent lap clocks to durable practice records."""

from collections import deque
from dataclasses import dataclass, field

from ..domain.practice import Attendance, Gate, Observation, REJOIN, Track, resolve_returns


@dataclass
class Stint:
    id: str
    vehicle: int
    gate: Gate
    track: Track
    review: bool = False
    count: int = 0
    best: float | None = None
    recent: deque = field(default_factory=lambda: deque(maxlen=8))

    def observe(self, store, at, observation):
        store.sample(self.id, at, observation.box)
        lap = self.gate.observe(at, observation.center)
        if lap:
            passed, duration = lap
            store.flush(lap=(self.id, self.count + 1, passed, duration))
            self.count += 1
            self.best = duration if self.best is None else min(self.best, duration)
            self.recent.append(dict(number=self.count, time=duration, estimated=False))


def returning_vehicle(profile, history, busy):
    """A single paint colour cannot establish identity across outings."""
    palette, size = profile
    if sum(value > .16 for value in palette[:8]) < 2:
        return None
    matches = {vehicle for vehicle, (colors, scale) in history
               if .8 <= size / scale <= 1.25 and len(palette) == len(colors)
               and sum(abs(a - b) for a, b in zip(palette, colors)) < .16}
    if len(matches) == 1 and matches.isdisjoint(busy):
        return matches.pop()
    return None


class Practice:
    def __init__(self, store, area, finish):
        self.store = store
        self.marks = dict(area=area, finish=finish)
        self.attendance = Attendance()
        self.run = None
        self.candidates = {}
        self.stints: dict[int, Stint] = {}

    def step(self, at: float, observations: list[Observation]):
        active = {car.key: car for car in self.attendance.update(at, observations)}
        # A first crossing can occur during admission. Keep only a provisional
        # clock until motion confirms the car. Noise never creates a Run.
        tracks = self.attendance.tracks
        for key in self.candidates.keys() - tracks.keys():
            del self.candidates[key]
        for key, car in tracks.items():
            if not car.confirmed and car.seen == at:
                if key not in self.candidates:
                    self.candidates[key] = Gate(self.marks['finish'])
                self.candidates[key].observe(at, car.observation.center)
        # A new detector key is not a new Session entry. Keep the Stint and
        # completed laps, but never time across a period without observations.
        arrivals = {key: car for key, car in tracks.items() if key not in self.stints}
        review = set()
        awaiting = set()
        if arrivals and self.stints:
            previous = {key: record.track for key, record in self.stints.items()}
            links, review = resolve_returns(previous, arrivals)
            for key, old in links.items():
                if key not in active:
                    awaiting.add(old)
                    continue
                car = active[key]
                record = self.stints[old]
                self.store.resume(record.id, car.first, (car.signature, car.observation.size))
                del self.stints[old]
                record.track = active[key]
                record.gate = self.candidates.pop(key)
                self.stints[key] = record
                tracks.pop(old, None)
                active.pop(old, None)

        left = self.stints.keys() - active.keys() - awaiting
        if left:
            closing = len(left) == len(self.stints)
            self.store.flush(leaving=[self.stints[k].id for k in left], reason='absent',
                             run=self.run if closing else None)
            if closing:
                self.run = None
            for key in left:
                del self.stints[key]

        board = []
        for key, car in active.items():
            if key not in self.stints:
                profile = (car.signature, car.observation.size)
                busy = {s.vehicle for s in self.stints.values()}
                vehicle = None if key in review else returning_vehicle(profile, self.store.profiles(), busy)
                self.run, stint, vehicle = self.store.admit(
                    self.run, car.first, self.marks, vehicle, profile, review=key in review)
                self.stints[key] = Stint(stint, vehicle, self.candidates.pop(key), car, key in review)
            record = self.stints[key]
            observed = car.seen == at
            if observed:
                record.observe(self.store, at, car.observation)
            if at - car.seen > REJOIN or car.uncertain:
                continue
            start = record.gate.start
            board.append(dict(id=record.vehicle, name=f'Car {record.vehicle}', best=record.best,
                              laps=list(record.recent), count=record.count, review=record.review,
                              current=at - start if start is not None and observed else None,
                              position=dict(bbox=car.observation.box, observed=observed)))
        self.store.checkpoint(at)
        return board

    def close(self, reason):
        self.store.flush(leaving=[s.id for s in self.stints.values()], reason=reason, run=self.run)
        self.run = None
        self.stints.clear()
        self.candidates.clear()
        self.attendance = Attendance()
