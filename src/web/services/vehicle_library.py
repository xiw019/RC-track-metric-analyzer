"""Explicit, owner-local vehicle identities. Assignments keep all original measurements."""
import re
import secrets

import cv2

from .activity_catalogue import Conflict, NotFound
from .practice_identity import VISIBLE_STINTS, add_entry, visible_stint
from . import reid_feedback, vehicle_shells


def _has(db, table):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()


def _names(db):
    if not _has(db, 'vehicle_names'):
        return {}
    return dict(db.execute('SELECT vehicle_id, name FROM vehicle_names ORDER BY name COLLATE NOCASE'))


def _shared(db, names):
    # Legacy named cars shared confirmed photos. Keep the two-column names table compatible.
    if not _has(db, 'vehicle_local_photos'):
        return names.keys()
    return names.keys() - {row[0] for row in db.execute('SELECT vehicle_id FROM vehicle_local_photos')}


def _save_scope(db, vehicle, cross_session):
    db.execute("""CREATE TABLE IF NOT EXISTS vehicle_local_photos (
        vehicle_id TEXT PRIMARY KEY REFERENCES practice_vehicles(id))""")
    if cross_session:
        db.execute('DELETE FROM vehicle_local_photos WHERE vehicle_id=?', (vehicle,))
    else:
        db.execute('INSERT OR IGNORE INTO vehicle_local_photos VALUES(?)', (vehicle,))


def _has_visible_car(db, session, vehicle=None):
    return db.execute(f"""SELECT 1 FROM {VISIBLE_STINTS}
        JOIN practice_entries e ON e.session=r.session AND e.number=s.vehicle
        WHERE r.session=? AND (? IS NULL OR e.vehicle_id=?) LIMIT 1""",
                      (session, vehicle, vehicle)).fetchone() is not None


def _numbers(db, session):
    return dict(db.execute('SELECT vehicle_id, number FROM practice_entries WHERE session=? ORDER BY number',
                           (session,)))


def run_names(db, session):
    if not _has(db, 'vehicle_names'):
        return {}
    return dict(db.execute("""SELECT number, name FROM practice_entries JOIN vehicle_names USING(vehicle_id)
        WHERE session=?""", (session,)))


class VehicleLibrary:
    def __init__(self, store):
        self.store = store

    def summary(self):
        """The closed library needs no images, assignment log or model fit."""
        with self.store.catalogue.transaction() as db:
            self.store._session(db)
            if not self.store._has_timing(db):
                return dict(stints=0, cars=0)
            return dict(db.execute(f"""SELECT count(*) AS stints, count(DISTINCT s.vehicle) AS cars
                FROM {VISIBLE_STINTS} WHERE r.session=?""", (self.store.session,)).fetchone())

    def read(self):
        with self.store.catalogue.transaction() as db:
            shells = vehicle_shells.Shells(db, self.store.session)
            data = self._snapshot(db, shells)
            training = reid_feedback.collect(db, self.store.session, data)
        return reid_feedback.recommend(data, *training, shells=shells)

    def _snapshot(self, db, shells):
        rows = self.store._history(db)
        if not rows:
            return dict(entries=[], identities=[])
        names = _names(db)
        shared = _shared(db, names)
        numbers = _numbers(db, self.store.session)
        visible = set()
        for row in rows:
            visible.add(row['vehicle_id'])
            if not shells.current(row['id'], row['vehicle_id']):
                row['previous_shell'] = True
        identities = [dict(id=k, name=names.get(k, ''), number=numbers.get(k), cross_session=k in shared,
                           shell_revision=shells.revision(k))
                      for k in dict.fromkeys([*names, *numbers]) if k in visible or k in names]
        return dict(entries=rows, identities=identities)

    def save_name(self, vehicle, name, previous, *, cross_session=None, previous_cross_session=None,
                  new_shell=False, previous_shell_revision=None):
        if previous_cross_session is not None and cross_session is None:
            raise Conflict('Refresh the vehicle library and try again.')
        with self.store.catalogue.transaction(write=True) as db:
            self.store._session(db)
            session = self.store.session
            if not self.store._has_timing(db) or not _has_visible_car(db, session):
                raise NotFound('Car not found.')
            names = _names(db)
            name = name.strip()
            if not name or any(k != vehicle and n.casefold() == name.casefold() for k, n in names.items()):
                raise Conflict('Choose a unique car name.')
            if vehicle is not None:
                known = vehicle in names or _has_visible_car(db, session, vehicle)
                if (not known or names.get(vehicle, '') != previous or
                        cross_session is not None and previous_cross_session != (vehicle in _shared(db, names))):
                    raise Conflict('Refresh the vehicle library and try again.')
            vehicle_shells.apply_shell_change(db, vehicle, previous_shell_revision, new_shell)
            if vehicle is None:
                vehicle = secrets.token_hex(12)
                db.execute('INSERT INTO practice_vehicles(id) VALUES(?)', (vehicle,))
            db.execute("""CREATE TABLE IF NOT EXISTS vehicle_names (
                vehicle_id TEXT PRIMARY KEY REFERENCES practice_vehicles(id), name TEXT NOT NULL)""")
            db.execute('INSERT OR REPLACE INTO vehicle_names VALUES(?,?)', (vehicle, name))
            if cross_session is not None:
                _save_scope(db, vehicle, cross_session)

    def _new_number(self, db, target, names):
        number = self.store.next_vehicle(db)
        if target is None:
            add_entry(db, self.store.session, number)
        elif target in names:
            db.execute('INSERT INTO practice_entries VALUES(?,?,?,?)',
                       (secrets.token_hex(12), self.store.session, number, target))
        else:
            raise NotFound('Car not found.')
        return number

    def move(self, changes):
        with self.store.assignment_batch() as db:
            if len({c.stint for c in changes}) != len(changes):
                raise Conflict('Select each stint once.')
            numbers = _numbers(db, self.store.session)
            names = _names(db)
            for change in changes:
                target = change.target
                # A null target means one new identity for the entire selection.
                if target not in numbers:
                    numbers[target] = self._new_number(db, target, names)
                self.store.assign_stint(db, change.stint, change.previous, numbers[target],
                                        revision=change.revision, known_entry=True,
                                        learn=change.learn, undo=change.undo)

    def delete_photo(self, stint, revision, shell_revision):
        with self.store.assignment_batch() as db:
            row = self.store.editable_stint(db, stint, revision)
            vehicle = db.execute('SELECT vehicle_id FROM practice_entries WHERE session=? AND number=?',
                                 (self.store.session, row['vehicle'])).fetchone()
            vehicle_shells.apply_shell_change(db, vehicle[0] if vehicle else None, shell_revision, new_shell=False)
            if not db.execute('DELETE FROM practice_photos WHERE stint=?', (stint,)).rowcount:
                raise NotFound('Saved photo not found.')
            db.execute('DELETE FROM practice_feedback WHERE stint=?', (stint,))
            # A saved clip must not regenerate the preview after its crop is removed.
            db.execute("""CREATE TABLE IF NOT EXISTS practice_deleted_photos (
                stint TEXT PRIMARY KEY REFERENCES stints(id))""")
            db.execute('INSERT INTO practice_deleted_photos VALUES(?)', (stint,))

    def photo(self, stint):
        with self.store.catalogue.transaction() as db:
            if not self.store._has_timing(db):
                raise NotFound('Stint not found.')
            row = visible_stint(db, self.store.session, stint)
            if _has(db, 'practice_deleted_photos') and db.execute(
                    'SELECT 1 FROM practice_deleted_photos WHERE stint=?', (stint,)).fetchone():
                return None
            if _has(db, 'practice_photos'):
                photo = db.execute('SELECT jpeg FROM practice_photos WHERE stint=?', (stint,)).fetchone()
                if photo:
                    return photo[0]
            # Legacy recordings use the regular 30 Hz clip clock. Never decode under the DB lock.
            if not db.execute("""SELECT 1 FROM practice_clips WHERE session=? AND run=? AND state='saved'""",
                              (self.store.session, row['run'])).fetchone():
                return None
            sample = db.execute("""SELECT at,x,y,width,height FROM positions WHERE stint=?
                ORDER BY width*height DESC LIMIT 1""", (stint,)).fetchone()
            if not sample:
                return None
            clip = db.execute("""SELECT name, started FROM practice_clips
                WHERE session=? AND run=? AND state='saved' AND started<=? ORDER BY started DESC LIMIT 1""",
                              (self.store.session, row['run'], sample['at'])).fetchone()
        if not clip or not re.fullmatch(r'[0-9a-f]{16}_Practice\.mp4', clip['name']):
            return None
        path = self.store.target(clip['name'])
        if not path.is_file() or path.is_symlink():
            return None
        reader = cv2.VideoCapture(str(path))
        try:
            if not reader.set(cv2.CAP_PROP_POS_FRAMES, round((sample['at'] - clip['started']) * 30)):
                return None
            ok, frame = reader.read()
            if not ok:
                return None
            x, y, w, h = map(round, tuple(sample)[1:])
            crop = cv2.resize(frame, (1280, 720))[max(0,y-3):y+h+3, max(0,x-3):x+w+3]
            if crop.size:
                ok, jpeg = cv2.imencode('.jpg', crop)
                if ok:
                    return jpeg.tobytes()
        finally:
            reader.release()
        return None
