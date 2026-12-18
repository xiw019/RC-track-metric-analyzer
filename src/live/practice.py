"""Relate attendance and independent lap clocks to durable practice records."""

from collections import deque
from dataclasses import dataclass, field

from ..domain.practice import Attendance, Gate, Observation, REJOIN


@dataclass
class Stint:
    id: str
    vehicle: int
    gate: Gate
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


class Practice:
    def __init__(self, store, area, finish):
        self.store = store
        self.marks = dict(area=area, finish=finish)
        self.attendance = Attendance()
        self.run = None
        self.stints: dict[int, Stint] = {}

    def step(self, at: float, observations: list[Observation]):
        active = {car.key: car for car in self.attendance.update(at, observations)}
        left = self.stints.keys() - active.keys()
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
                self.run, stint, vehicle = self.store.admit(self.run, at, self.marks)
                self.stints[key] = Stint(stint, vehicle, Gate(self.marks['finish']))
            record = self.stints[key]
            observed = car.seen == at
            if observed:
                record.observe(self.store, at, car.observation)
            if at - car.seen > REJOIN or car.uncertain:
                continue
            start = record.gate.start
            board.append(dict(id=record.vehicle, name=f'Car {record.vehicle}', best=record.best,
                              laps=list(record.recent), count=record.count,
                              current=at - start if start is not None and observed else None,
                              position=dict(bbox=car.observation.box, observed=observed)))
        return board

    def close(self, reason):
        self.store.flush(leaving=[s.id for s in self.stints.values()], reason=reason, run=self.run)
        self.run = None
        self.stints.clear()
        self.attendance = Attendance()
