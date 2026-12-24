"""Owner-local vehicles and Session numbers shared by recordings and live timing."""

from collections import defaultdict
from functools import cached_property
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

    def ensure_number(self, vehicle):
        """Only named cars may be brought in from a different Session."""
        if vehicle in self.numbers:
            return self.numbers[vehicle]
        if vehicle is None:
            vehicle = _create(self.db)
        elif vehicle not in self.named:
            raise NotFound('Car not found.')
        number = add_entry(self.db, self.session, vehicle=vehicle)
        self.numbers[vehicle] = number
        return number

    def visible(self, stints=None):
        """Anonymous numbers need current Session evidence."""
        cars = set(self.named)
        if stints is None:
            total = 0
            for vehicle, count in self.db.execute(f"""SELECT e.vehicle_id, count(*) FROM {VISIBLE_STINTS}
                JOIN practice_entries e ON e.session=r.session AND e.number=s.vehicle
                WHERE r.session=? GROUP BY e.vehicle_id""", (self.session,)):
                cars.add(vehicle)
                total += count
        else:
            total = len(stints)
            cars.update(row['vehicle_id'] for row in stints)
        cars.update(_recorded(self.db, self.workspace, self.session, cars))
        return total, cars

    def identities(self, stints=None):
        _, cars = self.visible(stints)
        return [dict(id=k, name=self.name(k), number=self.numbers.get(k))
                for k in dict.fromkeys([*self.named, *self.numbers]) if k in cars]

    def require_targets(self, targets):
        anonymous = {key for key in targets if key in self.numbers and key not in self.named}
        if anonymous and not anonymous <= self.visible()[1]:
            raise NotFound('Car not found.')

    def save_name(self, vehicle, name, *, cross_session=False):
        name = name.strip()
        if not name or any(k != vehicle and n.casefold() == name.casefold() for k, (n, _) in self.named.items()):
            raise Conflict('Choose a unique car name.')
        if vehicle is None:
            shared = True if cross_session is None else cross_session
            vehicle = _create(self.db, name, shared)
        else:
            shared, = self.db.execute(
                'UPDATE practice_vehicles SET name=?, shared=COALESCE(?, shared) WHERE id=? RETURNING shared',
                (name, cross_session, vehicle)).fetchone()
        self.named[vehicle] = name, bool(shared)
        return vehicle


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
