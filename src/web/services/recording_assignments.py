"""Explicit vehicle corrections scoped to one saved analysis of a Run source."""

from dataclasses import dataclass

from . import vehicle_directory
from .activity_catalogue import Conflict, NotFound, has_table


@dataclass(frozen=True, slots=True)
class _Assignment:
    vehicle: str | None = None
    revision: int = 0
    undo_to: int | None = None


def _install(db):
    vehicle_directory.install(db)
    # Trash hides the Run but keeps its history available for restore.
    db.execute("""CREATE TABLE IF NOT EXISTS recording_assignments (
        session TEXT NOT NULL, run TEXT NOT NULL, source TEXT NOT NULL, tracks_version TEXT NOT NULL,
        track INTEGER NOT NULL, revision INTEGER NOT NULL, vehicle TEXT, undo_to INTEGER,
        FOREIGN KEY (session, vehicle) REFERENCES practice_entries(session, vehicle_id),
        PRIMARY KEY (session, run, source, tracks_version, track, revision)) WITHOUT ROWID""")


def _scope(session, run, link, version):
    # A display-name edit can invalidate a form, but cannot create a new measurement.
    return session, run, link, version.partition(':')[0]


_LATEST = """WITH history AS (
    SELECT track, vehicle, revision, undo_to, session, run, source,
           ROW_NUMBER() OVER (PARTITION BY track ORDER BY revision DESC) AS rank
    FROM recording_assignments
    WHERE session=? AND run=? AND source=? AND tracks_version=?
)"""


def assigned_vehicles(db, session, run, link, tracks_version):
    """Resolve confirmed identities for a visible source in the caller's result snapshot."""
    if not has_table(db, 'recording_assignments'):
        return {}
    named = has_table(db, 'vehicle_names')
    name = "COALESCE(n.name,'')" if named else "''"
    join = 'LEFT JOIN vehicle_names n ON n.vehicle_id=h.vehicle' if named else ''
    rows = db.execute(_LATEST + f"""
        SELECT h.track, h.vehicle, {name}, e.number FROM history h
        JOIN practice_entries e ON e.session=h.session AND e.vehicle_id=h.vehicle
        JOIN visible_runs r ON r.session=h.session AND r.id=h.run
        JOIN run_sources s ON s.run=r.id AND s.id=h.source
        {join} WHERE h.rank=1""", _scope(session, run, link, tracks_version))
    return {track: dict(id=vehicle, name=name, number=number) for track, vehicle, name, number in rows}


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
        track = car.get('id')
        if type(track) is not int or not 1 <= track <= 2**63 - 1 or track in spans:
            raise Conflict('Invalid track ID in this recording.')
        frames = [row['frame'] for row in car['samples'] if row.get('observed', True)]
        spans[track] = (min(frames), max(frames)) if frames else None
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
    if change and not has_table(db, 'recording_assignments'):
        _install(db)
    names = vehicle_directory.names(db)
    numbers = vehicle_directory.numbers(db, session)
    states = {t: _Assignment() for t in spans}
    if has_table(db, 'recording_assignments'):
        rows = db.execute(_LATEST + ' SELECT track, vehicle, revision, undo_to FROM history WHERE rank=1', scope)
        for track, vehicle, revision, undo_to in rows:
            if track not in states:
                raise Conflict('Assignment history does not match this recording.')
            states[track] = _Assignment(vehicle, revision, undo_to)
    if change:
        targets = {c.vehicle for c in change.changes if c.vehicle in numbers and c.vehicle not in names}
        if targets and not targets <= vehicle_directory.visible(db, workspace, session, names)[1]:
            raise NotFound('Car not found.')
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
    scope = _scope(session, run, link, version)
    with store.lock:
        store.bound_report(workspace.home, report.source).verify_tracks(version)
        with workspace.catalogue.transaction(write=change is not None) as db:
            if report.source not in workspace.catalogue.result_sources(db, session, run)[1]:
                raise NotFound('Recording not found.')
            identities, tracks = _snapshot(db, workspace, scope, spans, change)
    return dict(session_id=session, run_id=run, link_id=link, tracks_version=version,
                identities=identities, tracks=tracks)
