"""Owner-local vehicles and Session numbers shared by recordings and live timing."""

from collections import defaultdict
import secrets

from . import measurement_index
from .activity_catalogue import Conflict, NotFound, bound_recordings
from .practice_identity import VISIBLE_STINTS


def _create(db, name=None, shared=True):
    vehicle = secrets.token_hex(12)
    db.execute('INSERT INTO practice_vehicles(id, name, shared) VALUES(?,?,?)', (vehicle, name, shared))
    return vehicle


def add_entry(db, session, *, vehicle=None):
    # Reserve every issued number, even before the first live Stint or after undo.
    number = db.execute('SELECT COALESCE(MAX(number),0)+1 FROM practice_entries WHERE session=?',
                        (session,)).fetchone()[0]
    if vehicle is None:
        vehicle = _create(db)
    db.execute('INSERT INTO practice_entries VALUES(?,?,?,?)', (secrets.token_hex(12), session, number, vehicle))
    return number


def numbers(db, session):
    return dict(db.execute('SELECT vehicle_id, number FROM practice_entries WHERE session=? ORDER BY number',
                           (session,)))


def ensure_number(db, session, vehicle, issued, named):
    """Only named cars may be brought in from a different Session."""
    if vehicle not in issued:
        if vehicle is not None and vehicle not in named:
            raise NotFound('Car not found.')
        issued[vehicle] = add_entry(db, session, vehicle=vehicle)
    return issued[vehicle]


def names(db):
    return dict(db.execute('SELECT id, name FROM practice_vehicles WHERE name IS NOT NULL ORDER BY name COLLATE NOCASE'))


def visible(db, workspace, session, named, *, stints=None):
    """Named cars belong to the owner. Anonymous numbers need current Session evidence."""
    cars = set(named)
    if stints is None:
        total = 0
        for vehicle, count in db.execute(f"""SELECT e.vehicle_id, count(*) FROM {VISIBLE_STINTS}
            JOIN practice_entries e ON e.session=r.session AND e.number=s.vehicle
            WHERE r.session=? GROUP BY e.vehicle_id""", (session,)):
            cars.add(vehicle)
            total += count
    else:
        # Live history already resolved the visible Runs in this transaction.
        total = len(stints)
        cars.update(row['vehicle_id'] for row in stints)
    cars.update(_recorded(db, workspace, session, cars))
    return total, cars


def identities(db, workspace, session, named, issued, *, stints=None):
    """Project the same owner names and Session numbers for either editor."""
    _, cars = visible(db, workspace, session, named, stints=stints)
    return [dict(id=k, name=named.get(k, ''), number=issued.get(k))
            for k in dict.fromkeys([*named, *issued]) if k in cars]


def require_targets(db, workspace, session, targets, named, issued):
    """Check a batch against one pre-edit directory. Undo validates its own history."""
    anonymous = {key for key in targets if key in issued and key not in named}
    if anonymous and not anonymous <= visible(db, workspace, session, named)[1]:
        raise NotFound('Car not found.')


def _recorded(db, workspace, session, known):
    # A reserved number outlives clear, undo, Trash and reanalysis. Resolve only
    # anonymous candidates without a visible Stint, against their current link.
    candidates = defaultdict(set)
    for link, version, vehicle in db.execute("""
        SELECT source, tracks_version, vehicle FROM current_assignments
        WHERE session=? AND vehicle IS NOT NULL""", (session,)):
        if vehicle not in known:
            candidates[link, version].add(vehicle)
    links = bound_recordings(db, list({link for link, _ in candidates}))
    reports = [workspace.store.bound_report(workspace.home, link) for link in links.values()]
    index = measurement_index.lookup_many(db, reports)
    for source in reports:
        indexed = index.get(source.video_id)
        version = indexed['analysis'] if indexed else source.artifact_version('tracks.json')
        yield from candidates.get((source.video_id, version), ())


def save_name(db, vehicle, name, existing, *, cross_session=False):
    name = name.strip()
    if not name or any(k != vehicle and n.casefold() == name.casefold() for k, n in existing.items()):
        raise Conflict('Choose a unique car name.')
    if vehicle is None:
        vehicle = _create(db, name, True if cross_session is None else cross_session)
    else:
        db.execute('UPDATE practice_vehicles SET name=?, shared=COALESCE(?, shared) WHERE id=?',
                   (name, cross_session, vehicle))
    existing[vehicle] = name
    return vehicle
