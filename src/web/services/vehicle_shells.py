"""Owner-local shell changes and the generation at which each Stint was admitted."""

from .activity_catalogue import Conflict, has_table


def _install(db):
    # No backfill: all pre-existing Stints precede the first change (event zero).
    db.execute("""CREATE TABLE vehicle_shells (
        event INTEGER PRIMARY KEY AUTOINCREMENT,
        vehicle_id TEXT NOT NULL REFERENCES practice_vehicles(id), revision INTEGER NOT NULL,
        UNIQUE(vehicle_id, revision))""")
    if has_table(db, 'stints'):
        capture_shells(db)


def capture_shells(db):
    """The first body change and first Live capture can happen in either order."""
    if not has_table(db, 'vehicle_shells') or has_table(db, 'stint_shells'):
        return
    db.execute("""CREATE TABLE stint_shells (
        stint TEXT PRIMARY KEY REFERENCES stints(id), event INTEGER NOT NULL REFERENCES vehicle_shells(event))""")
    db.execute("""CREATE TRIGGER capture_shell_event AFTER INSERT ON stints BEGIN
        INSERT INTO stint_shells(stint, event) SELECT NEW.id, MAX(event) FROM vehicle_shells;
    END""")


def apply_shell_change(db, vehicle, previous, new_shell):
    if previous is None and not new_shell:
        return
    installed = has_table(db, 'vehicle_shells')
    revision = 1
    if installed:
        revision = db.execute('SELECT COALESCE(MAX(revision), 1) FROM vehicle_shells WHERE vehicle_id=?',
                              (vehicle,)).fetchone()[0]
    if vehicle is None or previous != revision:
        raise Conflict('Refresh the vehicle library and try again.')
    if new_shell:
        if not installed:
            _install(db)
        db.execute('INSERT INTO vehicle_shells(vehicle_id, revision) VALUES(?,?)', (vehicle, revision + 1))


def current_filter(db):
    """Apply before ranking either confirmed training photos or live recall profiles."""
    if not has_table(db, 'vehicle_shells'):
        return ''
    return """AND COALESCE((SELECT event FROM stint_shells WHERE stint=s.id), 0) >=
        COALESCE((SELECT event FROM vehicle_shells WHERE vehicle_id=e.vehicle_id
                  ORDER BY revision DESC LIMIT 1), 0)"""


class Shells:
    """Read once per library snapshot. A reassignment changes the target, never the capture event."""

    def __init__(self, db, session):
        self.changes = {}
        self.captured = {}
        if not has_table(db, 'vehicle_shells'):
            return
        self.changes = {car: (revision, event) for car, revision, event in db.execute(
            'SELECT vehicle_id, MAX(revision), MAX(event) FROM vehicle_shells GROUP BY vehicle_id')}
        if not has_table(db, 'stint_shells'):
            return
        self.captured = dict(db.execute("""SELECT s.id, c.event FROM practice_runs r
            JOIN stints s ON s.run=r.id JOIN stint_shells c ON c.stint=s.id WHERE r.session=?""", (session,)))

    def revision(self, vehicle):
        return self.changes.get(vehicle, (1, 0))[0]

    def current(self, stint, vehicle):
        return self.captured.get(stint, 0) >= self.changes.get(vehicle, (1, 0))[1]
