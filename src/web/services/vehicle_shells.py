"""Owner-local shell changes and the generation at which each Stint was admitted."""

import json

from .activity_catalogue import Conflict


def apply_shell_change(db, vehicle, previous, new_shell):
    if previous is None and not new_shell:
        return
    revision = db.execute('SELECT COALESCE(MAX(revision), 1) FROM vehicle_shells WHERE vehicle_id=?',
                          (vehicle,)).fetchone()[0]
    if vehicle is None or previous != revision:
        raise Conflict('Refresh the vehicle library and try again.')
    if new_shell:
        db.execute('INSERT INTO vehicle_shells(vehicle_id, revision) VALUES(?,?)', (vehicle, revision + 1))


# Apply before ranking confirmed training photos or live recall profiles.
CURRENT_SHELL = """AND COALESCE((SELECT event FROM stint_shells WHERE stint=s.id), 0) >=
        COALESCE((SELECT event FROM vehicle_shells WHERE vehicle_id=e.vehicle_id
                  ORDER BY revision DESC LIMIT 1), 0)"""


class Shells:
    """Read once per library snapshot. A reassignment changes the target, never the capture event."""

    def __init__(self, db, rows):
        self.changes = {car: (revision, event) for car, revision, event in db.execute(
            'SELECT vehicle_id, MAX(revision), MAX(event) FROM vehicle_shells GROUP BY vehicle_id')}
        self.captured = {}
        if self.changes and rows:
            ids = json.dumps([row['id'] for row in rows])
            self.captured = dict(db.execute("""SELECT stint, event FROM stint_shells
                WHERE stint IN (SELECT value FROM json_each(?))""", (ids,)))

    def revision(self, vehicle):
        return self.changes.get(vehicle, (1, 0))[0]

    def current(self, stint, vehicle):
        return self.captured.get(stint, 0) >= self.changes.get(vehicle, (1, 0))[1]
