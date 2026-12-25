"""The vehicles of one Session with their cars, names and saved photos."""
from contextlib import contextmanager

import cv2

from ...analysis.metrics import vehicle_summaries
from .activity_catalogue import Conflict, NotFound
from .assignments import LIVE, assign, input_rules, observed_cars, source_version
from .practice_identity import history, require_session, visible_stint
from . import media, practice_video, reid_feedback, vehicle_shells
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

    def summary(self):
        """The closed library needs no photos, lap details or model fit."""
        with self.workspace.catalogue.transaction() as db:
            require_session(db, self.session)
            stints, cars = VehicleDirectory(db, self.workspace, self.session).visible()
            return dict(stints=stints, cars=len(cars))

    def read(self, source=LIVE):
        """The vehicles of the Session and the cars of one source: every Stint, or one recording."""
        with self.workspace.catalogue.transaction() as db:
            require_session(db, self.session)
            snapshot = self._snapshot(db, source)
        return self._present(*snapshot)

    def _snapshot(self, db, source):
        directory = VehicleDirectory(db, self.workspace, self.session)
        data = dict(session_id=self.session, source=source, version=source_version(db, self.session, source),
                    can_clear=input_rules(source).can_clear, identities=directory.identities())
        if source != LIVE:
            # A recording has no photos to compare and its laps belong to the Run metrics.
            data['entries'] = [dict(
                id=car.id, run=car.run, name=car.name, vehicle_id=car.decision.vehicle, on_track=False,
                revision=car.decision.revision, review=bool(car.decision.review),
                can_undo=car.decision.undo_to is not None)
                for car in observed_cars(db, self.session, source).values()]
            return data, None
        rows = history(db, self.session)
        shells = vehicle_shells.Shells(db, rows)
        for row in rows:
            if not shells.current(row['id'], row['vehicle_id']):
                row['previous_shell'] = True
        for car in data['identities']:
            car.update(cross_session=directory.shared(car['id']), shell_revision=shells.revision(car['id']))
        data.update(entries=rows, vehicles=vehicle_summaries(rows))
        return data, (*reid_feedback.collect(db, self.session, data), shells)

    @staticmethod
    def _present(data, training):
        # Decode photos and fit the model after the transaction.
        if training is None:
            return data
        *evidence, shells = training
        return reid_feedback.recommend(data, *evidence, shells=shells)

    def assign(self, source, batch):
        with self.assignment_batch() as db:
            assign(db, VehicleDirectory(db, self.workspace, self.session), self.session, source, batch)
            snapshot = self._snapshot(db, source)
        return self._present(*snapshot)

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

    def delete_photo(self, stint, revision, shell_revision):
        with self.assignment_batch() as db:
            row = visible_stint(db, self.session, stint)
            if row['reason'] is None or row['revision'] != revision:
                raise Conflict('Refresh the vehicle library and try again.')
            vehicle_shells.apply_shell_change(db, row['vehicle'], shell_revision, new_shell=False)
            if not db.execute('DELETE FROM practice_photos WHERE stint=?', (stint,)).rowcount:
                raise NotFound('Saved photo not found.')
            # A saved clip must not regenerate the preview after its crop is removed.
            db.execute('INSERT INTO practice_deleted_photos VALUES(?)', (stint,))

    def photo(self, stint):
        with self.workspace.catalogue.transaction() as db:
            if db is None:
                raise NotFound('Stint not found.')
            row = visible_stint(db, self.session, stint)
            deleted, photo = db.execute("""SELECT EXISTS(SELECT 1 FROM practice_deleted_photos WHERE stint=?1),
                (SELECT jpeg FROM practice_photos WHERE stint=?1)""", (stint,)).fetchone()
            if deleted or photo is not None:
                return None if deleted else photo
            preview = practice_video.preview_sample(db, self.session, row['run'], stint)
        if not preview:
            return None
        name, index, box = preview
        path = practice_video.clip_file(self.workspace.home / 'videos', name)
        if not path:
            return None
        try:
            frame = media.read_frame(path, index)
        except (ValueError, cv2.error):
            return None
        x, y, w, h = map(round, box)
        crop = cv2.resize(frame, (1280, 720))[max(0, y-3):y+h+3, max(0, x-3):x+w+3]
        if not crop.size:
            return None
        ok, jpeg = cv2.imencode('.jpg', crop)
        return jpeg.tobytes() if ok else None
