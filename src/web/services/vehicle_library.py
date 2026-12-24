"""Explicit, owner-local vehicle identities. Assignments keep all original measurements."""
from contextlib import contextmanager
import re

import cv2

from .activity_catalogue import Conflict, NotFound
from .practice_identity import history, record_change, require_session, visible_stint
from . import reid_feedback, vehicle_shells
from .vehicle_directory import VehicleDirectory


class VehicleLibrary:
    def __init__(self, workspace, session):
        self.workspace = workspace
        self.session = session

    @contextmanager
    def assignment_batch(self):
        with self.workspace.catalogue.transaction(write=True) as db:
            require_session(db, self.session)
            yield db

    def editable_stint(self, db, stint, revision):
        row = visible_stint(db, self.session, stint)
        if row['reason'] is None or db.execute(
                'SELECT count(*) FROM assignments WHERE stint=?', (stint,)).fetchone()[0] != revision:
            raise Conflict('Refresh the vehicle library and try again.')
        return row

    def summary(self):
        """The closed library needs no photos, lap details or model fit."""
        with self.workspace.catalogue.transaction() as db:
            require_session(db, self.session)
            stints, cars = VehicleDirectory(db, self.workspace, self.session).visible()
            return dict(stints=stints, cars=len(cars))

    def read(self):
        with self.workspace.catalogue.transaction() as db:
            rows = history(db, self.session)
            directory = VehicleDirectory(db, self.workspace, self.session)
            identities = directory.identities(rows)
            shells = vehicle_shells.Shells(db, self.session)
            for row in rows:
                if not shells.current(row['id'], row['vehicle_id']):
                    row['previous_shell'] = True
            for car in identities:
                car.update(cross_session=directory.shared(car['id']), shell_revision=shells.revision(car['id']))
            data = dict(entries=rows, identities=identities)
            training = reid_feedback.collect(db, self.session, data)
        return reid_feedback.recommend(data, *training, shells=shells)

    def save_name(self, vehicle, name, previous, *, cross_session=None, previous_cross_session=None,
                  new_shell=False, previous_shell_revision=None):
        if previous_cross_session is not None and cross_session is None:
            raise Conflict('Refresh the vehicle library and try again.')
        with self.assignment_batch() as db:
            directory = VehicleDirectory(db, self.workspace, self.session)
            if vehicle is not None:
                known = vehicle in directory.named or vehicle in directory.visible()[1]
                if (not known or directory.name(vehicle) != previous or
                        cross_session is not None and previous_cross_session != directory.shared(vehicle)):
                    raise Conflict('Refresh the vehicle library and try again.')
            vehicle_shells.apply_shell_change(db, vehicle, previous_shell_revision, new_shell)
            directory.save_name(vehicle, name, cross_session=cross_session)

    def move(self, changes):
        with self.assignment_batch() as db:
            if len({c.stint for c in changes}) != len(changes):
                raise Conflict('Select each stint once.')
            directory = VehicleDirectory(db, self.workspace, self.session)
            directory.require_targets(c.target for c in changes if not c.undo)
            # All Stints split by this edit belong to the same new car.
            targets = dict.fromkeys(c.target for c in changes)
            numbers = {target: directory.ensure_number(target) for target in targets}
            for change in changes:
                row = self.editable_stint(db, change.stint, change.revision)
                if row['vehicle'] != change.previous:
                    raise Conflict('Reopen the completed Stint before assigning a car.')
                number = numbers[change.target]
                if db.execute("""SELECT 1 FROM stints WHERE run=? AND vehicle=? AND id!=?
                        AND started<=? AND seen>=?""",
                        (row['run'], number, change.stint, row['seen'], row['started'])).fetchone():
                    raise Conflict('This car was already on track at that time.')
                record_change(db, change.stint, change.previous, number, learn=change.learn, undo=change.undo)

    def delete_photo(self, stint, revision, shell_revision):
        with self.assignment_batch() as db:
            row = self.editable_stint(db, stint, revision)
            vehicle = db.execute('SELECT vehicle_id FROM practice_entries WHERE session=? AND number=?',
                                 (self.session, row['vehicle'])).fetchone()
            vehicle_shells.apply_shell_change(db, vehicle[0] if vehicle else None, shell_revision, new_shell=False)
            if not db.execute('DELETE FROM practice_photos WHERE stint=?', (stint,)).rowcount:
                raise NotFound('Saved photo not found.')
            db.execute('DELETE FROM practice_feedback WHERE stint=?', (stint,))
            # A saved clip must not regenerate the preview after its crop is removed.
            db.execute('INSERT INTO practice_deleted_photos VALUES(?)', (stint,))

    def photo(self, stint):
        with self.workspace.catalogue.transaction() as db:
            if db is None:
                raise NotFound('Stint not found.')
            row = visible_stint(db, self.session, stint)
            if db.execute('SELECT 1 FROM practice_deleted_photos WHERE stint=?', (stint,)).fetchone():
                return None
            photo = db.execute('SELECT jpeg FROM practice_photos WHERE stint=?', (stint,)).fetchone()
            if photo:
                return photo[0]
            # Legacy recordings use the regular 30 Hz clip clock. Never decode under the DB lock.
            if not db.execute("""SELECT 1 FROM practice_clips WHERE session=? AND run=? AND state='saved'""",
                              (self.session, row['run'])).fetchone():
                return None
            sample = db.execute("""SELECT at,x,y,width,height FROM positions WHERE stint=?
                ORDER BY width*height DESC LIMIT 1""", (stint,)).fetchone()
            if not sample:
                return None
            clip = db.execute("""SELECT name, started FROM practice_clips
                WHERE session=? AND run=? AND state='saved' AND started<=? ORDER BY started DESC LIMIT 1""",
                              (self.session, row['run'], sample['at'])).fetchone()
        if not clip or not re.fullmatch(r'[0-9a-f]{16}_Practice\.mp4', clip['name']):
            return None
        path = self.workspace.clip_path(clip['name'])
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
