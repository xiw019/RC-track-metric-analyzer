"""Relate attendance and independent lap clocks to durable practice records."""

from collections import deque
import secrets
import threading
from dataclasses import dataclass, field
from math import dist

import numpy as np

from ..analysis import metrics
from ..analysis.metrics import Motion
from ..analysis.timing import CONTINUOUS, LIVE, Clock, measured_finish
from ..domain.livery import AppearanceMemory, matches_route_view
from ..domain.practice import (ABSENCE, PREDICTION_HORIZON, REJOIN, Attendance,
                               Observation, Track, resolve_returns)
from .track import floor_metres, on_camera, with_finish

PATH = 7200     # Positions of one car kept while no line exists, two minutes at 60 fps.
MARGIN = 3.     # Car sizes the line extends past the first passes. Later passes can be wider.
RECHECK = .5    # s between two attempts to choose a line from one car.


def start_line(path, projection):
    """The default line for a Run without one, or None until this car closed a full circuit.

    path lists (capture time, camera point, box size) of one car. The line comes from the
    rule that recordings use. It is ready when the path holds the start of the chosen
    straight and the Live clock times one complete lap of the same path across the line.
    By then the car has shown the whole circuit, so more laps cannot reveal a longer straight.
    """
    if not path:
        return None
    points = [point for _, point, _ in path]
    floor = floor_metres(points, projection) or [None] * len(path)
    chosen = measured_finish([(*row, metres) for row, metres in zip(path, floor)],
                             gap=CONTINUOUS, margin=MARGIN)
    if not chosen or not chosen['whole']:
        return None
    line = chosen['line']
    if floor[0] is not None:
        try:
            line = on_camera(line, projection)
        except (ValueError, np.linalg.LinAlgError):
            return None
    clock = Clock(line, LIVE)
    return line if any(lap and lap.whole for lap in (clock.observe(at, point) for at, point, _ in path)) else None


@dataclass
class Stint:
    id: str
    vehicle: int
    gate: Clock
    track: Track
    review: bool = False
    memory: AppearanceMemory = field(default_factory=AppearanceMemory)
    count: int = 0
    best: float | None = None
    recent: deque = field(default_factory=lambda: deque(maxlen=8))

    trail: deque = field(default_factory=lambda: deque(maxlen=120))
    # Kept only until the Run has a line.
    path: deque = field(default_factory=lambda: deque(maxlen=PATH))
    checked: float = -RECHECK
    motion: Motion = field(default_factory=Motion)
    speed: float | None = None    # km/h at the last position

    def lap(self, passage):
        self.count += 1
        self.best = passage.duration if self.best is None else min(self.best, passage.duration)
        self.recent.append(dict(number=self.count, time=passage.duration, estimated=passage.estimated))

    def retime(self, gate, laps):
        """Take the clock and the laps that a new line gives the saved positions."""
        self.gate, self.count, self.best = gate, 0, None
        self.recent.clear()
        self.path.clear()
        for passage in laps:
            self.lap(passage)

    def observe(self, store, at, observation):
        if store.projection:
            if self.trail and at - self.trail[-1][0] > .25:
                self.trail.clear()
            while self.trail and at - self.trail[0][0] > 2:
                self.trail.popleft()
            self.trail.append((at, observation.center))
        store.sample(self.id, at, observation.box)
        floor = floor_metres([observation.center], store.projection)
        self.speed = self.motion.push(at, floor[0] if floor else None)
        if self.gate.line is None:
            if self.path and at - self.path[-1][0] > LIVE.gap:
                self.path.clear()
            self.path.append((at, observation.center, max(observation.box[2:])))
        lap = self.gate.observe(at, observation.center)
        if lap and lap.whole:
            store.flush(lap=(self.id, self.count + 1, lap.at, lap.duration), motion=motion_of([self]))
            self.lap(lap)


def motion_of(records):
    return [(record.id, record.motion.summary()) for record in records]


def _acceleration(car, projection):
    """The newest acceleration and G of a car. They lag half a measuring window, about 0.2 s."""
    rows = [row for row in car.get('trail', ()) if row[0] >= car['trail'][-1][0] - .6]
    floor = floor_metres([point for _, point in rows], projection) if rows else None
    if not floor or not car['position']['observed']:
        return {}
    samples, fps = metrics.even_samples([at for at, _ in rows], floor)
    metrics.acceleration(samples, fps)
    return next((sample for sample in reversed(samples) if sample['accel'] is not None), {})


def now_rows(board, projection=None):
    """The live reading of each car on the board, in the names of the Run metrics contract.

    car is the Stint that the stored metrics list. Speed and G need a floor scale.
    """
    rows = []
    for car in board:
        measured = _acceleration(car, projection)
        rows.append(dict(car=car['stint'], lap=car['count'] + 1, elapsed=car['current'], speed=car['speed'],
                         observed=car['position']['observed'],
                         **{key: measured.get(key) for key in ('accel', 'g_long', 'g_lat', 'g_total')}))
    return rows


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


@dataclass(frozen=True)
class _CoveredClick:
    seen: float
    body: Observation
    velocity: tuple[float, float]
    cover: int

    @classmethod
    def hold(cls, car, at, current):
        if at > car.seen + PREDICTION_HORIZON:
            return None
        cx, cy = car.observation.center
        covers = []
        for other in current.values():
            if other.seen != at or other.observation.size <= car.observation.size:
                continue
            x, y, w, h = other.observation.box
            if x <= cx <= x + w and y <= cy <= y + h:
                covers.append(other.key)
        if len(covers) != 1:
            return None
        return cls(car.seen, car.observation, car.velocity, covers[0])

    def separated(self, car, observations):
        """Require independent motion and just one compatible body, even among untracked boxes."""
        old, new = self.body, car.observation
        if car.shared_with is not None or dist(old.center, new.center) < old.size:
            return False
        if sum((b - a) * v for a, b, v in zip(old.center, new.center, self.velocity)) <= 0:
            return False
        return [o for o in observations if matches_route_view(old, o)] == [new]


class CarChoices:
    """Expose temporary handles. Only the capture thread may start a clock."""

    def __init__(self):
        self._lock = threading.Lock()
        self._tokens = {}
        self._pending: dict[int, _CoveredClick | None] = {}
        self.visible = []

    def choose(self, token):
        with self._lock:
            key = next((k for k, handle in self._tokens.items() if handle == token), None)
            if key is None or key in self._pending:
                raise ValueError('Car no longer available. Click a visible car.')
            self._pending[key] = None

    def _resolve(self, at, current, observations):
        selected, waiting = set(), {}
        for key, click in self._pending.items():
            car = current.get(key)
            if car is None or (click and at > click.seen + PREDICTION_HORIZON):
                continue
            if car.seen == at:
                if click is None or click.separated(car, observations):
                    selected.add(key)
                continue
            # Keep the original key privately while a larger confirmed box covers it.
            # The public token disappears immediately, even if the click later succeeds.
            held = _CoveredClick.hold(car, at, current)
            if held and (click is None or held == click):
                waiting[key] = held
        self._pending = waiting
        return selected

    def update(self, at, current, timed=(), observations=()):
        with self._lock:
            selected = self._resolve(at, current, observations)
            self._tokens = {k: self._tokens.get(k) or secrets.token_hex(12)
                            for k, car in current.items() if car.seen == at and k not in timed and k not in selected}
            self.visible = [dict(token=token, bbox=current[k].observation.box)
                            for k, token in self._tokens.items()]
            return selected


# One final appearance sample, measured from the earlier car's admission deadline.
FINAL_VOTE_WINDOW = .12


def _final_votes(at, arrivals, links, review):
    """Keep a pair together only if both earned two independent votes on time."""
    waiting = set()
    for key, car in arrivals.items():
        other = arrivals.get(car.partner)
        if other is None or other.partner != key or key > other.key:
            continue
        deadline = min(car.first, other.first) + REJOIN
        if at < deadline:
            continue
        a, b = car.confidence, other.confidence
        if (car.seen == other.seen == at and at <= deadline + FINAL_VOTE_WINDOW
                and a.second_at is not None and a.second_at <= deadline
                and b.second_at is not None and b.second_at <= deadline and a.winner != b.winner):
            if key in review and other.key in review:
                waiting.update((key, other.key))
            continue
        # A skipped frame can deliver a third vote after the deadline. Reject
        # both links before either Stint is resumed, even if both boxes vanished.
        for track in (car, other):
            links.pop(track.key, None)
            review.add(track.key)
            track.confidence.confirm(at, None)
    return waiting


class Practice:
    def __init__(self, store, finish, *, selected_only=False, on_depart=None):
        self.choices = CarChoices() if selected_only else None
        self.store = store
        self._on_depart = on_depart
        self.finish = finish    # None until a line is placed
        self.default = False    # True once the system chose the line
        self.attendance = Attendance(selected_only=selected_only)
        self.candidates = {}
        self._identifying: tuple[Track, ...] = ()
        self._held: dict[int, tuple[Track, list[tuple[float, Observation]]]] = {}
        self.stints: dict[int, Stint] = {}

    @property
    def identifying(self) -> int:
        return len(self._identifying)

    def place(self, finish, *, default=False):
        """Time the whole Run in this view from one line, including the laps driven before it."""
        timed = self.store.retime(finish, with_finish(self.store.projection, finish, default))
        self.finish, self.default = finish, default
        for record in self.stints.values():
            record.retime(*timed[record.id])
        for key in self.candidates:
            self.candidates[key] = Clock(finish, LIVE)

    def _choose_line(self, at):
        for record in self.stints.values():
            if record.track.seen == at and at - record.checked >= RECHECK:
                record.checked = at
                line = start_line(record.path, self.store.projection)
                if line:
                    return self.place(line, default=True)

    def step(self, at: float, observations: list[Observation]):
        board = self._step(at, observations)
        if self.finish is None:
            self._choose_line(at)
        return board

    def _step(self, at, observations):
        rivals = tuple(s.track for s in self.stints.values() if s.review or s.memory.resumed)
        reviewed = frozenset(k for k, s in self.stints.items() if s.review)
        pending = frozenset(self.candidates.keys() - self._held.keys())
        present = self.attendance.update(at, observations, rivals=rivals, reviewed=reviewed,
                                         pending=pending, timed=self.stints.keys())
        active = {car.key: car for car in present}
        if self.choices:
            return self._selected_step(at, active, observations)
        # A first crossing can occur during admission. Keep only a provisional
        # clock until motion confirms the car. Noise never creates a Run.
        tracks = self.attendance.tracks
        for key in self.candidates.keys() - tracks.keys() - self._held.keys():
            del self.candidates[key]
        for key, car in tracks.items():
            if not car.confirmed and car.seen == at and car.shared_with is None:
                if key not in self.candidates:
                    self.candidates[key] = Clock(self.finish, LIVE)
                self.candidates[key].observe(at, car.observation.center)
        review = self._reassociate(at, active, tracks)
        board = self._board(at, active, observations, review)
        # Admission consumes a provisional clock. Only confirmed cars still
        # visible with one of those clocks are waiting for an identity.
        self._identifying = tuple(car for car in present if car.seen == at and not car.uncertain
                                  and car.key in self.candidates)
        return board

    def _selected_step(self, at, active, observations):
        # Never transfer consent to a different observation track by appearance.
        current = {k: car for k, car in active.items()
                   if not car.uncertain and at - car.seen <= REJOIN}
        self._depart(self.stints.keys() - current.keys())
        for key in sorted(self.choices.update(at, current, self.stints, observations)):
            self.candidates[key] = Clock(self.finish, LIVE)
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
            board.append(dict(id=record.vehicle, stint=record.id, name=f'Car {record.vehicle}', best=record.best,
                              laps=list(record.recent), count=record.count, review=record.review,
                              speed=record.speed if observed else None,
                              current=at - start.at if start is not None and observed else None,
                              position=dict(bbox=car.observation.box, observed=observed)))
            if self.store.projection and observed:
                board[-1]['trail'] = list(record.trail)
        self.store.checkpoint(at)
        return board

    def _admit(self, car, review, *, started=None):
        profile = (car.signature, car.observation.size)
        busy = {s.vehicle for s in self.stints.values()}
        vehicle = None if review else returning_vehicle(profile, self.store.profiles(), busy)
        stint, vehicle = self.store.admit(
            car.first if started is None else started, vehicle, profile, review=review)
        self.stints[car.key] = Stint(stint, vehicle, self.candidates.pop(car.key), car, review)

    def _pending_returns(self, at, active, arrivals, previous, links, review):
        """Advance each provisional clock once while waiting for visual evidence."""
        awaiting = set()
        for key, car in arrivals.items():
            if key in links or key in self._held:
                continue
            pending = key in review and (car.confidence is not None or car.body_confidence is not None)
            for old, prior in previous.items():
                if (prior.uncertain or len(prior.trail) < 30
                        or not REJOIN < car.first - prior.seen < ABSENCE):
                    continue
                if len(previous) > 1 and (prior.pigment[1] < .1 or (
                        car.pigment[1] > .1 and prior.pigment[0] != car.pigment[0])):
                    continue
                # A fast car may have emerged on another part of the circuit.
                if at < car.first + REJOIN:
                    awaiting.add(old)
                    pending = True
                else:
                    review.add(key)
            if pending and key in active and at < car.first + REJOIN:
                self.candidates[key].observe(at, car.observation.center)
                del active[key]
        return awaiting

    def _hold_returns(self, at, active, arrivals, links, review):
        """Buffer confirmed observations until we can save them under one owner."""
        waiting = _final_votes(at, arrivals, links, review)
        for key in review:
            car = arrivals[key]
            if car.body_candidates and car.confirmed and at < car.first + REJOIN:
                waiting.add(key)
        for key in waiting:
            car = active.pop(key, None)
            if car is not None:
                self._held.setdefault(key, (car, []))[1].append((at, car.observation))
        return waiting

    def _reassociate(self, at, active, tracks):
        """Retain completed laps, but never time across a period without observations."""
        arrivals = {key: car for key, car in tracks.items() if key not in self.stints}
        for key, car in arrivals.items():
            if car.seen != at:
                active.pop(key, None)
        arrivals = {k: v for k, v in arrivals.items() if at - v.seen <= .25}
        review = set()
        awaiting = set()
        finishing = set()
        if arrivals and self.stints:
            previous = {key: record.track for key, record in self.stints.items()}
            memories = {key: s.memory for key, s in self.stints.items() if not s.review}
            links, review = resolve_returns(previous, arrivals, memories=memories)
            finishing = self._hold_returns(at, active, arrivals, links, review)
            awaiting = self._pending_returns(at, active, arrivals, previous, links, review)
            for key, old in links.items():
                if key not in active:
                    awaiting.add(old)
                    continue
                car = active[key]
                record = self.stints[old]
                self.store.resume(record.id, car.first)
                del self.stints[old]
                record.memory.resume()
                record.track = active[key]
                record.gate = self.candidates.pop(key)
                self.stints[key] = record
                tracks.pop(old, None)
                active.pop(old, None)

        for key in self._held.keys() - finishing:
            self._release(key)
            if key in tracks:
                awaiting.add(key)
        self._depart(self.stints.keys() - active.keys() - awaiting)
        return review

    def _release(self, key):
        car, samples = self._held.pop(key)
        if key not in self.stints:
            self._admit(car, True)
        for at, observation in samples:
            self.stints[key].observe(self.store, at, observation)

    def _depart(self, left):
        if left:
            records = sorted((self.stints[k] for k in left), key=lambda s: (s.track.seen, s.vehicle), reverse=True)
            self.store.flush(leaving=[s.id for s in records], reason='absent', motion=motion_of(records))
            for key in left:
                del self.stints[key]
            if self._on_depart:
                self._on_depart(records)

    def _save_pending(self):
        """Save the last visible returns without advancing their clocks a second time."""
        for key in list(self._held):
            self._release(key)
        for car in self._identifying:
            # Releasing a buffered return already consumed its provisional clock.
            if car.key not in self.candidates:
                continue
            self._admit(car, True)
            stint = self.stints[car.key].id
            for at, obs in car.trail:
                self.store.sample(stint, at, obs.box)
            if car.seen > car.trail[-1][0]:
                self.store.sample(stint, car.seen, car.observation.box)

    def close(self, reason):
        self._save_pending()
        self.store.flush(leaving=[s.id for s in self.stints.values()], reason=reason,
                         motion=motion_of(self.stints.values()))
        self.stints.clear()
        self.candidates.clear()
        self._identifying = ()
        if self.choices:
            self.choices.update(0., {})
        self.attendance = Attendance(selected_only=self.choices is not None)
