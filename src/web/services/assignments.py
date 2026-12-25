"""The one log of which vehicle drove an observed car, for Live timing and recordings.

A car is a Stint of a Live capture or a track of one saved analysis. The view
observed_cars lists both, under the same car IDs that the Run metrics return. Each
decision appends a revision and the latest one is current. Undo appends a copy of
the decision that was replaced, so A -> B -> A cannot revive an old editor.
"""

from dataclasses import dataclass, replace
import json

from .activity_catalogue import Conflict, NotFound
from .recording_store import TracksChanged, current_analysis


@dataclass(frozen=True, slots=True)
class Input:
    """The rules that differ between the two inputs. Everything else is shared."""

    # Live admits every Stint with a car. A recorded track starts without one.
    can_clear: bool
    # A running camera recalls cars from the saved Stints, so they must not change.
    locked_by_camera: bool


LIVE = 'live'


def input_rules(source):
    if source == LIVE:
        return Input(can_clear=False, locked_by_camera=True)
    return Input(can_clear=True, locked_by_camera=False)


@dataclass(frozen=True, slots=True)
class Decision:
    vehicle: str | None = None
    revision: int = 0
    review: bool = True
    # The revision that confirmed the photo of this car for training.
    label: int | None = None
    undo_to: int | None = None


@dataclass(frozen=True, slots=True)
class ObservedCar:
    id: str
    run: str
    name: str | None
    first: float | None
    last: float | None
    open: bool
    decision: Decision


_DECISION = 'a.vehicle, COALESCE(a.revision, 0), COALESCE(a.review, 1), a.label, a.undo_to'


def source_version(db, session, source):
    """The analysis version that an editor of this source must still show. Live has none."""
    if source == LIVE:
        return None
    if not db.execute('SELECT 1 FROM visible_sources WHERE id=? AND session=?', (source, session)).fetchone():
        raise NotFound('Recording not found.')
    analysis = current_analysis(db, source)
    if analysis is None:
        raise NotFound('No tracking results yet.')
    return analysis.version


def observed_cars(db, session, source):
    rows = db.execute(f"""SELECT o.car, o.run, o.name, o.first, o.last, o.open, {_DECISION}
        FROM observed_cars o LEFT JOIN current_assignments a ON a.car=o.car
        WHERE o.session=? AND o.source=? ORDER BY o.position""", (session, source))
    return {row[0]: ObservedCar(*row[:6], Decision(*row[6:])) for row in rows}


def assigned_vehicles(db, session, cars):
    """The vehicles of the given car IDs. A car without a vehicle is left out."""
    # Keep the requested cars outermost for indexed probes even in dense assignment histories.
    return {car: dict(id=vehicle, name=name, number=number) for car, vehicle, name, number in db.execute("""
        SELECT a.car, a.vehicle, COALESCE(v.name, ''), e.number
        FROM json_each(?) j CROSS JOIN current_assignments a ON a.car=j.value AND a.session=?
        JOIN practice_entries e ON e.session=a.session AND e.vehicle_id=a.vehicle
        JOIN practice_vehicles v ON v.id=a.vehicle""", (json.dumps(cars), session))}


def record(db, session, car, decision):
    db.execute("""INSERT INTO assignments(session, car, revision, vehicle, review, label, undo_to)
        VALUES(?,?,?,?,?,?,?)""", (session, car, decision.revision, decision.vehicle, decision.review,
                                   decision.label, decision.undo_to))


def _assigned(current, vehicle, learn):
    revision = current.revision + 1
    # Withdrawing a training photo without a new car leaves an open question open.
    unresolved = current.review and not learn and vehicle == current.vehicle
    return Decision(vehicle, revision, review=vehicle is None or unresolved,
                    label=revision if learn and vehicle else None, undo_to=current.revision)


def _undone(db, car, current):
    if current.undo_to is None:
        raise Conflict('Cannot undo this vehicle assignment.')
    row = db.execute(f'SELECT {_DECISION} FROM assignments a WHERE car=? AND revision=?',
                     (car, current.undo_to)).fetchone()
    # A recorded track has no row before its first assignment.
    previous = Decision(*row) if row else Decision()
    return replace(previous, revision=current.revision + 1)


def _check_overlap(cars, runs):
    # Compare on the clock of one Run and only after all changes, including swaps.
    assigned = [car for car in cars if car.run in runs and car.decision.vehicle is not None]
    if any(car.first is None for car in assigned):
        raise Conflict('This track has no observed frames.')
    last = {}
    for car in sorted(assigned, key=lambda car: car.first):
        key = car.run, car.decision.vehicle
        if key in last and car.first <= last[key]:
            raise Conflict('This car was already on track at that time.')
        last[key] = max(car.last, last.get(key, car.last))


def assign(db, directory, session, source, batch):
    """Apply every change of one batch, or none of them, in the caller's transaction."""
    if batch.version != source_version(db, session, source):
        raise TracksChanged()
    if len({change.car for change in batch.changes}) != len(batch.changes):
        raise Conflict('Select each car once.')
    cars = observed_cars(db, session, source)
    targets = {change.vehicle for change in batch.changes} - {None}
    directory.require_targets(targets)
    if 'new' in targets:
        # Every car split by this edit belongs to the same new vehicle.
        new = directory.create(batch.new_name)
    elif batch.new_name is not None:
        raise Conflict('Choose one new car for the selection.')
    for change in batch.changes:
        car = cars.get(change.car)
        if car is None:
            raise NotFound('This car is no longer available.')
        if car.open or car.decision.revision != change.revision:
            raise Conflict('This assignment changed. Refresh before assigning a car.')
        if change.undo:
            if change.vehicle is not None:
                raise Conflict('Cannot undo this vehicle assignment.')
            decision = _undone(db, car.id, car.decision)
        else:
            vehicle = new if change.vehicle == 'new' else change.vehicle
            if vehicle is not None:
                directory.ensure_number(vehicle)
            elif not input_rules(source).can_clear:
                raise Conflict('A Stint always needs a car.')
            decision = _assigned(car.decision, vehicle, change.learn)
        record(db, session, car.id, decision)
        cars[car.id] = replace(car, decision=decision)
    _check_overlap(cars.values(), {cars[change.car].run for change in batch.changes})
