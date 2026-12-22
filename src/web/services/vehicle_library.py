"""Explicit, owner-local vehicle identities. Assignments keep all original measurements."""
import re
import secrets

import cv2

from .activity_catalogue import Conflict, NotFound
from .practice_identity import VISIBLE_STINTS, add_entry, visible_stint
from . import reid_feedback


def _has(db, table):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()


def _names(db):
    if not _has(db, 'vehicle_names'):
        return {}
    return dict(db.execute('SELECT vehicle_id, name FROM vehicle_names ORDER BY name COLLATE NOCASE'))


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
            data = self._snapshot(db)
            training = reid_feedback.collect(db, self.store.session, data)
        return reid_feedback.recommend(data, *training)

    def _snapshot(self, db):
        rows = self.store._history(db)
        names = _names(db)
        if not rows:
            return dict(entries=[], identities=[])
        numbers = dict(db.execute('SELECT vehicle_id, number FROM practice_entries WHERE session=? ORDER BY number',
                                  (self.store.session,)))
        visible = {row['vehicle_id'] for row in rows}
        identities = [dict(id=k, name=names.get(k, ''), number=numbers.get(k))
                      for k in dict.fromkeys([*names, *numbers]) if k in visible or k in names]
        return dict(entries=rows, identities=identities)

    def save_name(self, vehicle, name, previous):
        with self.store.catalogue.transaction(write=True) as db:
            data = self._snapshot(db)
            if not data['entries']:
                raise NotFound('Car not found.')
            name = name.strip()
            if not name or any(c['id'] != vehicle and c['name'].casefold() == name.casefold()
                               for c in data['identities']):
                raise Conflict('Choose a unique car name.')
            if vehicle is None:
                vehicle = secrets.token_hex(12)
                db.execute('INSERT INTO practice_vehicles(id) VALUES(?)', (vehicle,))
            elif not any(c['id'] == vehicle and c['name'] == previous for c in data['identities']):
                raise Conflict('Refresh the vehicle library and try again.')
            db.execute("""CREATE TABLE IF NOT EXISTS vehicle_names (
                vehicle_id TEXT PRIMARY KEY REFERENCES practice_vehicles(id), name TEXT NOT NULL)""")
            db.execute('INSERT OR REPLACE INTO vehicle_names VALUES(?,?)', (vehicle, name))

    def move(self, changes):
        with self.store.catalogue.transaction(write=True) as db:
            self.store._session(db)
            if not self.store._has_timing(db):
                raise NotFound('Stint not found.')
            session = self.store.session
            numbers = dict(db.execute('SELECT vehicle_id, number FROM practice_entries WHERE session=? ORDER BY number',
                                      (session,)))
            names = _names(db)
            if len({c.stint for c in changes}) != len(changes):
                raise Conflict('Select each stint once.')
            for change in changes:
                target = change.target
                if target not in numbers:
                    number = self.store.next_vehicle(db)
                    if target is None:
                        add_entry(db, session, number)
                    elif target in names:
                        db.execute('INSERT INTO practice_entries VALUES(?,?,?,?)',
                                   (secrets.token_hex(12), session, number, target))
                    else:
                        raise NotFound('Car not found.')
                    numbers[target] = number
                self.store._assign(db, change.stint, change.previous, numbers[target],
                                   revision=change.revision, known_entry=True, learn=change.learn, undo=change.undo)

    def photo(self, stint):
        with self.store.catalogue.transaction() as db:
            if not self.store._has_timing(db):
                raise NotFound('Stint not found.')
            row = visible_stint(db, self.store.session, stint)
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
