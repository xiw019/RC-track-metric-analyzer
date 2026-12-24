"""Owner-local vehicles and Session numbers shared by recordings and live timing."""

import secrets

from .activity_catalogue import Conflict, NotFound, has_table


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


def add_entry(db, session, number=None, *, vehicle=None):
    if number is None:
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
