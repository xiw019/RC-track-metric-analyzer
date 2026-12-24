"""Owner-local vehicles and Session numbers shared by recordings and live timing."""

from collections import defaultdict
import secrets

from . import measurement_index
from .activity_catalogue import VISIBLE_RUNS, Conflict, NotFound, has_table


def install(db):
    db.execute("""CREATE TABLE IF NOT EXISTS practice_vehicles (
        id TEXT PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("""CREATE TABLE IF NOT EXISTS practice_entries (
        id TEXT PRIMARY KEY, session TEXT NOT NULL, number INTEGER NOT NULL,
        vehicle_id TEXT NOT NULL REFERENCES practice_vehicles(id),
        UNIQUE(session, number), UNIQUE(session, vehicle_id))""")


def _create(db):
    vehicle = secrets.token_hex(12)
    db.execute('INSERT INTO practice_vehicles(id) VALUES(?)', (vehicle,))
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
    if not has_table(db, 'practice_entries'):
        return {}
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
    if not has_table(db, 'vehicle_names'):
        return {}
    return dict(db.execute('SELECT vehicle_id, name FROM vehicle_names ORDER BY name COLLATE NOCASE'))


def visible(db, workspace, session, named):
    """Named cars belong to the owner. Anonymous numbers need current Session evidence."""
    cars = set(named)
    stints = 0
    if has_table(db, 'practice_runs'):
        for vehicle, count in db.execute(f"""SELECT e.vehicle_id, count(*) FROM {VISIBLE_RUNS}
            JOIN stints s ON s.run=r.id
            JOIN practice_entries e ON e.session=r.session AND e.number=s.vehicle
            WHERE r.session=? GROUP BY e.vehicle_id""", (session,)):
            cars.add(vehicle)
            stints += count
    if has_table(db, 'recording_assignments'):
        cars.update(_recorded(db, workspace, session, cars))
    return stints, cars


def require_targets(db, workspace, session, targets, named, issued):
    """Check a batch against one pre-edit directory. Undo validates its own history."""
    anonymous = {key for key in targets if key in issued and key not in named}
    if anonymous and not anonymous <= visible(db, workspace, session, named)[1]:
        raise NotFound('Car not found.')


def _recorded(db, workspace, session, known):
    # A reserved number outlives clear, undo, Trash and reanalysis. Resolve only
    # anonymous candidates without a visible Stint, against their current link.
    candidates = defaultdict(set)
    for run, link, version, vehicle in db.execute("""
        SELECT a.run, a.source, a.tracks_version, a.vehicle FROM recording_assignments a
        JOIN visible_sources l ON l.session=a.session AND l.run=a.run AND l.id=a.source
        WHERE a.session=? AND a.vehicle IS NOT NULL AND NOT EXISTS (
            SELECT 1 FROM recording_assignments b WHERE b.session=a.session AND b.run=a.run
            AND b.source=a.source AND b.tracks_version=a.tracks_version
            AND b.track=a.track AND b.revision>a.revision)""", (session,)):
        if vehicle not in known:
            candidates[run, link, version].add(vehicle)
    sources = {key[1] for key in candidates}
    for run in {key[0] for key in candidates}:
        _, links = workspace.catalogue.result_sources(db, session, run)
        for link in links:
            if link.link.id not in sources:
                continue
            source = workspace.store.bound_report(workspace.home, link)
            indexed = measurement_index.lookup(db, source)
            version = indexed['analysis'] if indexed else source.artifact_version('tracks.json')
            yield from candidates.get((run, source.video_id, version), ())


def save_name(db, vehicle, name, existing, *, cross_session=False):
    name = name.strip()
    if not name or any(k != vehicle and n.casefold() == name.casefold() for k, n in existing.items()):
        raise Conflict('Choose a unique car name.')
    if vehicle is None:
        vehicle = _create(db)
    db.execute("""CREATE TABLE IF NOT EXISTS vehicle_names (
        vehicle_id TEXT PRIMARY KEY REFERENCES practice_vehicles(id), name TEXT NOT NULL)""")
    db.execute('INSERT OR REPLACE INTO vehicle_names VALUES(?,?)', (vehicle, name))
    if cross_session is not None:
        db.execute("""CREATE TABLE IF NOT EXISTS vehicle_local_photos (
            vehicle_id TEXT PRIMARY KEY REFERENCES practice_vehicles(id))""")
        if cross_session:
            db.execute('DELETE FROM vehicle_local_photos WHERE vehicle_id=?', (vehicle,))
        else:
            db.execute('INSERT OR IGNORE INTO vehicle_local_photos VALUES(?)', (vehicle,))
    return vehicle
