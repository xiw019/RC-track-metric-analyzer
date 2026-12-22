"""Relate attendance and independent lap clocks to durable practice records."""

from collections import deque
import secrets
import threading
from dataclasses import dataclass, field

from ..domain.livery import AppearanceMemory
from ..domain.practice import ABSENCE, Attendance, Gate, Observation, REJOIN, Track, resolve_returns


@dataclass
class Stint:
    id: str
    vehicle: int
    gate: Gate
    track: Track
    review: bool = False
    memory: AppearanceMemory = field(default_factory=AppearanceMemory)
    count: int = 0
    best: float | None = None
    recent: deque = field(default_factory=lambda: deque(maxlen=8))

    trail: deque = field(default_factory=lambda: deque(maxlen=120))

    def observe(self, store, at, observation):
        if store.projection:
            if self.trail and at - self.trail[-1][0] > .25:
                self.trail.clear()
            while self.trail and at - self.trail[0][0] > 2:
                self.trail.popleft()
            self.trail.append((at, observation.center))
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


class CarChoices:
    """Expose temporary handles. Only the capture thread may start a clock."""

    def __init__(self):
        self._lock = threading.Lock()
        self._tokens = {}
        self._pending = set()
        self.visible = []

    def choose(self, token):
        with self._lock:
            if token not in self._tokens.values() or token in self._pending:
                raise ValueError('Car no longer available. Click a visible car.')
            self._pending.add(token)

    def update(self, visible):
        with self._lock:
            selected = {k for k in visible if self._tokens.get(k) in self._pending}
            self._pending.clear()
            self._tokens = {k: self._tokens.get(k) or secrets.token_hex(12)
                            for k in visible if k not in selected}
            self.visible = [dict(token=token, bbox=visible[k].observation.box)
                            for k, token in self._tokens.items()]
            return selected


class Practice:
    def __init__(self, store, area, finish, *, selected_only=False, on_depart=None):
        self.choices = CarChoices() if selected_only else None
        self.store = store
        self._on_depart = on_depart
        self.marks = dict(area=area, finish=finish)
        self.attendance = Attendance()
        self.run = None
        self.candidates = {}
        self.stints: dict[int, Stint] = {}

    def step(self, at: float, observations: list[Observation]):
        rivals = tuple(s.track for s in self.stints.values() if s.review or s.memory.resumed)
        active = {car.key: car for car in self.attendance.update(at, observations, rivals=rivals)}
        if self.choices:
            return self._selected_step(at, active, observations)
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
        review = self._reassociate(at, active, tracks)
        return self._board(at, active, observations, review)

    def _selected_step(self, at, active, observations):
        # Never transfer consent to a different observation track by appearance.
        current = {k: car for k, car in active.items()
                   if not car.uncertain and at - car.seen <= REJOIN}
        self._depart(self.stints.keys() - current.keys())
        visible = {k: car for k, car in current.items()
                   if k not in self.stints and car.seen == at}
        for key in sorted(self.choices.update(visible)):
            self.candidates[key] = Gate(self.marks['finish'])
            self._admit(current[key], False, started=at)
        timed = {k: current[k] for k in self.stints}
        return self._board(at, timed, observations, set())

    def _board(self, at, active, observations, review):
        board = []
        for key, car in active.items():
            if key not in self.stints:
                self._admit(car, key in review)
            record = self.stints[key]
            observed = car.seen == at
            if observed:
                record.observe(self.store, at, car.observation)
                if not record.review:
                    record.memory.observe(car, observations)
            if at - car.seen > REJOIN or car.uncertain:
                continue
            start = record.gate.start
            board.append(dict(id=record.vehicle, name=f'Car {record.vehicle}', best=record.best,
                              laps=list(record.recent), count=record.count, review=record.review,
                              current=at - start if start is not None and observed else None,
                              position=dict(bbox=car.observation.box, observed=observed)))
            if self.store.projection and observed:
                board[-1]['trail'] = list(record.trail)
        self.store.checkpoint(at)
        return board

    def _admit(self, car, review, *, started=None):
        profile = (car.signature, car.observation.size)
        busy = {s.vehicle for s in self.stints.values()}
        vehicle = None if review else returning_vehicle(profile, self.store.profiles(), busy)
        self.run, stint, vehicle = self.store.admit(
            self.run, car.first if started is None else started, self.marks, vehicle, profile, review=review)
        self.stints[car.key] = Stint(stint, vehicle, self.candidates.pop(car.key), car, review)

    def _reassociate(self, at, active, tracks):
        """Retain completed laps, but never time across a period without observations."""
        arrivals = {key: car for key, car in tracks.items() if key not in self.stints}
        for key, car in arrivals.items():
            if car.seen != at:
                active.pop(key, None)
        arrivals = {k: v for k, v in arrivals.items() if at - v.seen <= .25}
        review = set()
        awaiting = set()
        if arrivals and self.stints:
            previous = {key: record.track for key, record in self.stints.items()}
            memories = {key: s.memory for key, s in self.stints.items() if not s.review}
            links, review = resolve_returns(previous, arrivals, memories=memories)
            # Pending evidence uses the same admission budget as a long loss.
            for key in review:
                car = arrivals[key]
                if (key in active and (car.confidence is not None or car.body_confidence is not None)
                        and at < car.first + REJOIN):
                    self.candidates[key].observe(at, car.observation.center)
                    del active[key]
            # A fast car may have emerged on another part of the circuit.
            # Gather more evidence before issuing a provisional number.
            for old, prior in previous.items():
                for key, car in arrivals.items():
                    if (key in links or prior.uncertain or len(prior.trail) < 30
                            or not REJOIN < car.first - prior.seen < ABSENCE):
                        continue
                    if len(previous) > 1 and (prior.pigment[1] < .1 or (
                            car.pigment[1] > .1 and prior.pigment[0] != car.pigment[0])):
                        continue
                    if at - car.first < 2:
                        awaiting.add(old)
                        if key in active:
                            self.candidates[key].observe(at, car.observation.center)
                            del active[key]
                    else:
                        review.add(key)
            for key, old in links.items():
                if key not in active:
                    awaiting.add(old)
                    continue
                car = active[key]
                record = self.stints[old]
                self.store.resume(record.id, car.first, (car.signature, car.observation.size))
                del self.stints[old]
                record.memory.resume()
                record.track = active[key]
                record.gate = self.candidates.pop(key)
                self.stints[key] = record
                tracks.pop(old, None)
                active.pop(old, None)

        self._depart(self.stints.keys() - active.keys() - awaiting)
        return review

    def _depart(self, left):
        if left:
            closing = len(left) == len(self.stints)
            records = sorted((self.stints[k] for k in left), key=lambda s: (s.track.seen, s.vehicle), reverse=True)
            self.store.flush(leaving=[s.id for s in records], reason='absent',
                             run=self.run if closing else None)
            if closing:
                self.run = None
            for key in left:
                del self.stints[key]
            if self._on_depart:
                self._on_depart(records)

    def close(self, reason):
        self.store.flush(leaving=[s.id for s in self.stints.values()], reason=reason, run=self.run)
        self.run = None
        self.stints.clear()
        self.candidates.clear()
        if self.choices:
            self.choices.update({})
        self.attendance = Attendance()
