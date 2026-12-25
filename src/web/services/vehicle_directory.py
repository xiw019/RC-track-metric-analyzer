"""Owner-local vehicles and Session numbers shared by recordings and live timing."""

from functools import cached_property
import secrets

from .activity_catalogue import Conflict, NotFound


def _create(db, name=None, shared=True):
    vehicle = secrets.token_hex(12)
    db.execute('INSERT INTO practice_vehicles(id, name, shared) VALUES(?,?,?)', (vehicle, name, shared))
    return vehicle


def add_entry(db, session, *, vehicle=None):
    """Reserve the next number, even before the first Stint or after undo, and return (vehicle, number)."""
    number = db.execute('SELECT COALESCE(MAX(number),0)+1 FROM practice_entries WHERE session=?',
                        (session,)).fetchone()[0]
    if vehicle is None:
        vehicle = _create(db)
    db.execute('INSERT INTO practice_entries VALUES(?,?,?,?)', (secrets.token_hex(12), session, number, vehicle))
    return vehicle, number


class VehicleDirectory:
    """One catalogue transaction. Recheck visibility after assignments change."""

    def __init__(self, db, workspace, session):
        self.db = db
        self.workspace = workspace
        self.session = session
        self.named = {key: (name, bool(shared)) for key, name, shared in db.execute(
            'SELECT id, name, shared FROM practice_vehicles WHERE name IS NOT NULL ORDER BY name COLLATE NOCASE')}

    def name(self, vehicle):
        return self.named.get(vehicle, ('', False))[0]

    def shared(self, vehicle):
        return self.named.get(vehicle, ('', False))[1]

    @cached_property
    def numbers(self):
        return dict(self.db.execute('SELECT vehicle_id, number FROM practice_entries WHERE session=? ORDER BY number',
                                    (self.session,)))

    def create(self, name=None):
        """Add a vehicle for this Session. Without a name it shows only its number."""
        if name is not None:
            return self.save_name(None, name)
        vehicle, number = add_entry(self.db, self.session)
        self.numbers[vehicle] = number
        return vehicle

    def ensure_number(self, vehicle):
        """Only named cars may be brought in from a different Session."""
        if vehicle not in self.numbers:
            if vehicle not in self.named:
                raise NotFound('Car not found.')
            _, self.numbers[vehicle] = add_entry(self.db, self.session, vehicle=vehicle)

    def visible(self):
        """Count the Stints and find the cars. Anonymous numbers need current Session evidence."""
        # A reserved number outlives clear, undo, Trash and reanalysis.
        cars = set(self.named)
        stints = 0
        for vehicle, live, count in self.db.execute("""SELECT a.vehicle, o.source='live', count(*)
                FROM observed_cars o JOIN current_assignments a ON a.car=o.car
                WHERE o.session=? AND a.vehicle IS NOT NULL GROUP BY 1, 2""", (self.session,)):
            cars.add(vehicle)
            stints += count if live else 0
        return stints, cars

    def identities(self):
        _, cars = self.visible()
        return [dict(id=k, name=self.name(k), number=self.numbers.get(k))
                for k in dict.fromkeys([*self.named, *self.numbers]) if k in cars]

    def require_targets(self, targets):
        anonymous = {key for key in targets if key in self.numbers and key not in self.named}
        if anonymous and not anonymous <= self.visible()[1]:
            raise NotFound('Car not found.')

    def save_name(self, vehicle, name, *, cross_session=None):
        name = name.strip()
        if not name or any(k != vehicle and n.casefold() == name.casefold() for k, (n, _) in self.named.items()):
            raise Conflict('Choose a unique car name.')
        if vehicle is None:
            shared = bool(cross_session)
            vehicle = _create(self.db, name, shared)
        else:
            shared, = self.db.execute(
                'UPDATE practice_vehicles SET name=?, shared=COALESCE(?, shared) WHERE id=? RETURNING shared',
                (name, cross_session, vehicle)).fetchone()
        self.named[vehicle] = name, bool(shared)
        return vehicle
