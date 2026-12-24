"""Explicit vehicle corrections scoped to one saved analysis of a Run source."""

from dataclasses import dataclass
import json

from . import vehicle_directory
from .activity_catalogue import Conflict, NotFound


@dataclass(frozen=True, slots=True)
class _Assignment:
    vehicle: str | None = None
    revision: int = 0
    undo_to: int | None = None


def assigned_vehicles(db, session, scopes):
    """Resolve only the selected (Run, source, analysis) triples in this snapshot."""
    assigned = {}
    if not scopes:
        return assigned
    # Keep the requested scopes outermost for indexed probes even in dense assignment histories.
    rows = db.execute("""
        SELECT a.source, a.track, a.vehicle, COALESCE(v.name,''), e.number
        FROM json_each(?) j CROSS JOIN current_assignments a
          ON a.session=? AND a.run=json_extract(j.value,'$[0]') AND a.source=json_extract(j.value,'$[1]')
          AND a.tracks_version=json_extract(j.value,'$[2]')
        JOIN practice_entries e ON e.session=a.session AND e.vehicle_id=a.vehicle
        JOIN practice_vehicles v ON v.id=a.vehicle""", (json.dumps(scopes), session))
    for link, track, vehicle, name, number in rows:
        assigned.setdefault(link, {})[track] = dict(id=vehicle, name=name, number=number)
    return assigned


def _previous(db, scope, track, revision):
    if revision == 0:
        return _Assignment()
    row = db.execute("""SELECT vehicle, revision, undo_to FROM recording_assignments
        WHERE session=? AND run=? AND source=? AND tracks_version=? AND track=? AND revision=?""",
                     (*scope, track, revision)).fetchone()
    if not row:
        raise Conflict('Missing vehicle assignment history.')
    return _Assignment(*row)


def _spans(saved):
    spans = {}
    for car in saved['cars']:
        frames = [row['frame'] for row in car['samples'] if row.get('observed', True)]
        spans[car['id']] = (min(frames), max(frames)) if frames else None
    return spans


def _check_overlap(states, spans):
    # Compare only within this recording's clock and only after all changes (including swaps).
    assigned = []
    for track, state in states.items():
        if state.vehicle is not None:
            if spans[track] is None:
                raise Conflict('This track has no observed frames.')
            assigned.append((state.vehicle, *spans[track]))
    last = {}
    for vehicle, start, end in sorted(assigned):
        if start <= last.get(vehicle, -1):
            raise Conflict('This car was already on track at that time.')
        last[vehicle] = end


def _apply(db, scope, states, spans, names, numbers, batch):
    if len({c.track for c in batch.changes}) != len(batch.changes):
        raise Conflict('Select each track once.')
    new_vehicle = None
    if batch.new_name is not None:
        if any(c.undo or c.vehicle is not None for c in batch.changes):
            raise Conflict('Choose one new car for the selection.')
        new_vehicle = vehicle_directory.save_name(db, None, batch.new_name, names)
        names[new_vehicle] = batch.new_name.strip()
    for change in batch.changes:
        track = change.track
        if track not in states:
            raise NotFound('Track not found.')
        current = states[track]
        if current.revision != change.revision:
            raise Conflict('This track changed. Reopen the recording before assigning a car.')
        if change.undo:
            if change.vehicle is not None or current.undo_to is None:
                raise Conflict('Cannot undo this vehicle assignment.')
            previous = _previous(db, scope, track, current.undo_to)
            vehicle, undo_to = previous.vehicle, previous.undo_to
        else:
            vehicle, undo_to = new_vehicle or change.vehicle, current.revision
            if vehicle == current.vehicle:
                continue
            if vehicle is not None:
                vehicle_directory.ensure_number(db, scope[0], vehicle, numbers, names)
        # Undo is itself a new revision. A -> B -> A cannot revive an old editor.
        states[track] = _Assignment(vehicle, current.revision + 1, undo_to)
        db.execute('INSERT INTO recording_assignments VALUES(?,?,?,?,?,?,?,?)',
                   (*scope, track, current.revision + 1, vehicle, undo_to))
    _check_overlap(states, spans)


def _snapshot(db, workspace, scope, spans, change):
    session = scope[0]
    names = vehicle_directory.names(db)
    numbers = vehicle_directory.numbers(db, session)
    states = {t: _Assignment() for t in spans}
    rows = db.execute("""SELECT track, vehicle, revision, undo_to FROM current_assignments
        WHERE session=? AND run=? AND source=? AND tracks_version=?""", scope)
    for track, vehicle, revision, undo_to in rows:
        if track not in states:
            raise Conflict('Assignment history does not match this recording.')
        states[track] = _Assignment(vehicle, revision, undo_to)
    if change:
        vehicle_directory.require_targets(db, workspace, session, (c.vehicle for c in change.changes), names, numbers)
        _apply(db, scope, states, spans, names, numbers, change)
    _, visible = vehicle_directory.visible(db, workspace, session, names)
    identities = [dict(id=k, name=names.get(k, ''), number=numbers.get(k))
                  for k in dict.fromkeys([*numbers, *names]) if k in visible]
    tracks = [dict(id=k, vehicle=s.vehicle, revision=s.revision, can_undo=s.undo_to is not None)
              for k, s in states.items()]
    return identities, tracks


def recording_assignments(workspace, session, run, link, *, change=None):
    store = workspace.store
    report = store.report_source(workspace.owner, session, run, link)
    with store.lock:
        version = change.tracks_version if change else report.tracks_version()
    # Parse large files outside both locks. Recheck ownership and publication before use.
    spans = _spans(report.read_tracks(guard=store.lock, expected=version))
    # An alias edit invalidates a form without creating a new measurement.
    scope = session, run, link, version.partition(':')[0]
    with store.lock:
        store.bound_report(workspace.home, report.source).verify_tracks(version)
        with workspace.catalogue.transaction(write=change is not None) as db:
            if report.source != workspace.catalogue.bound_recording(db, link):
                raise NotFound('Recording not found.')
            identities, tracks = _snapshot(db, workspace, scope, spans, change)
    return dict(session_id=session, run_id=run, link_id=link, tracks_version=version,
                identities=identities, tracks=tracks)
