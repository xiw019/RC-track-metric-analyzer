"""Commit live observations without rewriting the Session on every frame."""

from __future__ import annotations

import hashlib
import logging
import json
import secrets
from pathlib import Path

from ...domain.activity import Run
from . import practice_identity as identity
from .activity_catalogue import CatalogueUnavailable, Conflict, NotFound, _activity, _document
from .activity_workspace import ActivityWorkspace
from .practice_writer import Measurements, PracticeWriter


log = logging.getLogger(__name__)


class PracticeStore:
    """One capture writer per desktop library. All times use the input clock."""

    def __init__(self, workspace: ActivityWorkspace, session: str):
        self.workspace = workspace
        self.catalogue = workspace.catalogue
        self.session = session
        self.pending = []
        self.photos = {}
        self.unlinked_clips = []
        self.last_flush = None
        self.writer = None
        self.run = None
        self.scope = None
        self.projection = None

    def start_stream(self):
        if self.writer is not None:
            raise RuntimeError('Practice writer already started.')
        self.writer = PracticeWriter(self.catalogue.path)
        self.last_flush = None

    def stop_stream(self):
        if self.writer:
            try:
                self.flush()
            finally:
                writer, self.writer = self.writer, None
                writer.close()

    @classmethod
    def recover_library(cls, workspace):
        with workspace.catalogue.transaction() as db:
            if not cls._has_timing(db):
                return
            upgrade = not db.execute("SELECT 1 FROM sqlite_master WHERE name='practice_tracks'").fetchone()
            sessions = db.execute("""SELECT session FROM practice_runs WHERE reason IS NULL
                UNION SELECT session FROM practice_clips WHERE state='writing'""").fetchall()
        if upgrade:
            with workspace.catalogue.transaction(write=True) as db:
                identity.install(db)
        for key, in sessions:
            cls(workspace, key).recover()

    def prepare(self):
        self.catalogue.get(self.session)
        with self.catalogue.transaction(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS practice_runs (
                id TEXT PRIMARY KEY, session TEXT, started REAL, marks TEXT,
                created TEXT DEFAULT CURRENT_TIMESTAMP, reason TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS stints (
                id TEXT PRIMARY KEY, run TEXT, vehicle INTEGER, started REAL, seen REAL,
                profile TEXT, reason TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS passages (
                stint TEXT, number INTEGER, at REAL, duration REAL, PRIMARY KEY(stint, number))""")
            db.execute("""CREATE TABLE IF NOT EXISTS positions (
                stint TEXT, at REAL, x REAL, y REAL, width REAL, height REAL,
                PRIMARY KEY(stint, at)) WITHOUT ROWID""")
            db.execute("""CREATE TABLE IF NOT EXISTS practice_clips (
                name TEXT PRIMARY KEY, session TEXT, run TEXT, started REAL,
                created TEXT DEFAULT CURRENT_TIMESTAMP, state TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS assignments (
                stint TEXT, previous INTEGER, vehicle INTEGER, changed TEXT DEFAULT CURRENT_TIMESTAMP)""")
            db.execute("CREATE INDEX IF NOT EXISTS run_session ON practice_runs(session)")
            db.execute("CREATE INDEX IF NOT EXISTS stint_run ON stints(run)")
            db.execute("""CREATE TABLE IF NOT EXISTS live_geometry (
                stint TEXT PRIMARY KEY, projection TEXT NOT NULL)""")
            identity.install(db)
        self.recover()

    def recover(self):
        """Call under the camera lease before starting a new writer."""
        with self.catalogue.transaction(write=True) as db:
            db.execute("""UPDATE stints SET reason='interrupted' WHERE reason IS NULL
                AND run IN (SELECT id FROM practice_runs WHERE session=?)""", (self.session,))
            db.execute("UPDATE practice_runs SET reason='interrupted' WHERE session=? AND reason IS NULL",
                       (self.session,))
            clips = db.execute("""SELECT name, run FROM practice_clips
                WHERE session=? AND state='writing'""", (self.session,)).fetchall()
        for name, run in clips:
            try:
                if self.target(name).is_file():
                    self.publish(name, run)
                else:
                    self.clip_state(name, 'interrupted')
            except ValueError:
                log.warning('Keeping unreadable practice clip %s for inspection', name, exc_info=True)
                self.clip_state(name, 'unreadable')
            except (Conflict, NotFound, OSError, CatalogueUnavailable):
                # Leave transient failures pending for the next recovery attempt.
                log.warning('Deferred practice clip %s', name, exc_info=True)
        with self.catalogue.transaction() as db:
            self.unlinked_clips = [row[0] for row in db.execute("""SELECT name FROM practice_clips
                WHERE session=? AND state IN ('unreadable','writing') ORDER BY name""", (self.session,))]

    @staticmethod
    def _has_timing(db):
        return db is not None and db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='practice_runs'").fetchone() is not None

    def _session(self, db):
        row = db.execute('SELECT body FROM activities WHERE id=?', (self.session,)).fetchone() if db else None
        if not row:
            raise NotFound('Session not found.')
        try:
            return _activity(row[0])
        except (KeyError, ValueError, TypeError) as exc:
            raise CatalogueUnavailable('Could not read the activity record.') from exc

    def begin_run(self, scope, name=''):
        """Reserve one Run before calibration. Empty intervals do not close it."""
        with self.catalogue.transaction(write=True) as db:
            activity = self._session(db)
            if self.run or db.execute('SELECT 1 FROM practice_runs WHERE session=? AND reason IS NULL',
                                      (self.session,)).fetchone():
                raise Conflict('This Session already has an active Run.')
            run = Run(secrets.token_hex(12), name.strip() or activity.next_run_name())
            db.execute('UPDATE activities SET body=?, version=version+1 WHERE id=?',
                       (_document(activity.add_run(run)), self.session))
            db.execute('INSERT INTO practice_runs(id,session,started,marks) VALUES(?,?,?,?)',
                       (run.id, self.session, 0., json.dumps(dict(scope=scope))))
        self.run, self.scope = run, scope

    def end_run(self, reason):
        if self.run:
            with self.catalogue.transaction(write=True) as db:
                db.execute('UPDATE stints SET reason=? WHERE run=? AND reason IS NULL', (reason, self.run.id))
                db.execute('UPDATE practice_runs SET reason=? WHERE id=? AND reason IS NULL', (reason, self.run.id))

    def admit(self, run, at, marks, vehicle=None, profile=None, *, review=False):
        self.flush()
        if self.run:
            run = self.run.id
        stint = secrets.token_hex(12)
        with self.catalogue.transaction(write=True) as db:
            activity = self._session(db)
            if run is None:
                run = secrets.token_hex(12)
                updated = activity.add_run(Run(run, activity.next_run_name()))
                db.execute('UPDATE activities SET body=?, version=version+1 WHERE id=?',
                           (_document(updated), self.session))
                db.execute('INSERT INTO practice_runs(id,session,started,marks) VALUES(?,?,?,?)',
                           (run, self.session, at, json.dumps(marks)))
            elif not any(item.id == run for item in activity.runs) or not db.execute(
                    'SELECT 1 FROM practice_runs WHERE id=? AND session=? AND reason IS NULL',
                    (run, self.session)).fetchone():
                raise Conflict('This Run is no longer active.')
            method = 'review' if review else 'new'
            if vehicle is None:
                vehicle = self.next_vehicle(db)
                identity.add_entry(db, self.session, vehicle)
            else:
                method = 'recall'
                if not db.execute('SELECT 1 FROM practice_entries WHERE session=? AND number=?',
                                  (self.session, vehicle)).fetchone():
                    raise NotFound('Car not found.')
                if db.execute("""SELECT 1 FROM stints WHERE run=? AND vehicle=?
                        AND (reason IS NULL OR seen>=?)""", (run, vehicle, at)).fetchone():
                    raise Conflict('This car was already on track at that time.')
            db.execute('INSERT INTO stints VALUES(?,?,?,?,?,?,NULL)',
                       (stint, run, vehicle, at, at, json.dumps(profile)))
            identity.add_track(db, stint, at, method, profile)
            if self.run and self.projection:
                db.execute('INSERT INTO live_geometry VALUES(?,?)', (stint, json.dumps(self.projection)))
        return run, stint, vehicle

    def resume(self, stint, at, profile):
        """Add a boundary only after all earlier observations are committed."""
        self.flush()
        with self.catalogue.transaction(write=True) as db:
            if not db.execute("""SELECT 1 FROM stints s JOIN practice_runs r ON r.id=s.run
                    WHERE s.id=? AND s.reason IS NULL AND r.session=? AND s.seen<?""",
                    (stint, self.session, at)).fetchone():
                raise Conflict('This Stint cannot accept another observation track.')
            identity.add_track(db, stint, at, 'resume', profile)
            db.execute('UPDATE stints SET seen=? WHERE id=?', (at, stint))

    def sample(self, stint, at, box):
        self.pending.append((stint, at, *box))
        if len(self.pending) >= 600:
            self.flush(wait=False)

    def checkpoint(self, at):
        if self.writer:
            self.writer.check()
        if self.pending and (self.last_flush is None or at < self.last_flush or at - self.last_flush >= 1):
            self.flush(wait=False)

    def flush(self, *, lap=None, leaving=(), reason=None, run=None, wait=True):
        if not (self.pending or self.photos or lap or leaving or run):
            if self.writer and wait:
                self.writer.check(wait=True)
            return
        batch = Measurements(tuple(self.pending), lap, tuple(leaving), reason, None if self.run else run,
                             tuple(self.photos.items()))
        if self.writer:
            self.writer.submit(batch, wait=wait or bool(lap or leaving or run))
        else:
            with self.catalogue.transaction(write=True) as db:
                batch.apply(db)
        if self.pending:
            self.last_flush = self.pending[-1][1]
            self.pending.clear()
        self.photos.clear()

    def next_vehicle(self, db):
        return db.execute("""SELECT COALESCE(MAX(number),0)+1 FROM (
            SELECT vehicle AS number, run FROM stints UNION ALL
            SELECT previous, run FROM assignments JOIN stints ON stints.id=assignments.stint
            ) JOIN practice_runs r ON r.id=run WHERE r.session=?""", (self.session,)).fetchone()[0]

    def profiles(self):
        with self.catalogue.transaction() as db:
            return [(r['vehicle'], json.loads(r['profile'])) for r in db.execute("""
                SELECT s.vehicle, s.profile FROM stints s JOIN practice_runs r ON s.run=r.id
                WHERE r.session=? AND s.reason IS NOT NULL AND s.profile!='null'
                AND EXISTS (SELECT 1 FROM activities a, json_each(a.body, '$.runs') j
                            WHERE a.id=r.session AND json_extract(j.value, '$.id')=s.run)
                AND s.vehicle=COALESCE((SELECT previous FROM assignments WHERE stint=s.id
                                        ORDER BY rowid LIMIT 1), s.vehicle)
                AND NOT EXISTS (SELECT 1 FROM practice_tracks WHERE stint=s.id AND method='review')
                ORDER BY s.rowid DESC LIMIT 100""", (self.session,))]

    def assign(self, stint, previous, vehicle):
        with self.catalogue.transaction(write=True) as db:
            self._assign(db, stint, previous, vehicle)

    def _assign(self, db, stint, previous, vehicle, *, revision=None, known_entry=False, learn=True, undo=False):
        activity = self._session(db)
        if not self._has_timing(db):
            raise NotFound('Stint not found.')
        row = db.execute("""SELECT s.* FROM stints s JOIN practice_runs r ON r.id=s.run
            WHERE s.id=? AND r.session=?""", (stint, self.session)).fetchone()
        if not row or not any(r.id == row['run'] for r in activity.runs):
            raise NotFound('Stint not found.')
        if row['reason'] is None or row['vehicle'] != previous:
            raise Conflict('Reopen the completed Stint before assigning a car.')
        if revision is not None and db.execute(
                'SELECT count(*) FROM assignments WHERE stint=?', (stint,)).fetchone()[0] != revision:
            raise Conflict('Reopen the completed Stint before assigning a car.')
        if vehicle is None:
            vehicle = self.next_vehicle(db)
            identity.add_entry(db, self.session, vehicle)
        elif not known_entry and not db.execute("""SELECT 1 FROM stints s JOIN practice_runs r ON s.run=r.id
                WHERE r.session=? AND s.vehicle=?""", (self.session, vehicle)).fetchone():
            raise NotFound('Car not found.')
        if db.execute("""SELECT 1 FROM stints WHERE run=? AND vehicle=? AND id!=?
                AND started<=? AND seen>=?""",
                (row['run'], vehicle, stint, row['seen'], row['started'])).fetchone():
            raise Conflict('This car was already on track at that time.')
        identity.record_change(db, stint, previous, vehicle, learn=learn, undo=undo)

    def history(self):
        with self.catalogue.transaction() as db:
            return self._history(db)

    def _history(self, db):
        visible = {run.id for run in self._session(db).runs}
        if not self._has_timing(db):
            return []
        rows = db.execute("""SELECT s.id, s.run, s.vehicle, s.started, s.seen, s.reason, r.created,
            e.id AS entry_id, e.vehicle_id FROM stints s JOIN practice_runs r ON s.run=r.id
            JOIN practice_entries e ON e.session=r.session AND e.number=s.vehicle
            WHERE r.session=? ORDER BY s.rowid""", (self.session,))
        return identity.describe(db, (row for row in rows if row['run'] in visible))

    def target(self, name) -> Path:
        if Path(name).name != name:
            raise ValueError('Invalid clip name.')
        return self.workspace.store.videos_dir(self.workspace.owner) / name

    def reserve(self, run, at):
        name = f'{secrets.token_hex(8)}_Practice.mp4'
        with self.catalogue.transaction(write=True) as db:
            db.execute("""INSERT INTO practice_clips(name,session,run,started,state)
                VALUES(?,?,?,?,'writing')""", (name, self.session, run, at))
        return self.target(name)

    def clip_state(self, name, state):
        with self.catalogue.transaction(write=True) as db:
            db.execute('UPDATE practice_clips SET state=? WHERE session=? AND name=?',
                       (state, self.session, name))

    def publish(self, name, run):
        # A retry after a crash returns the same recording view.
        if run:
            asset = hashlib.sha256(name.encode()).hexdigest()[:24]
            _, version = self.catalogue.get(self.session)
            self.workspace.attach(self.session, run, asset, None, None, version)
        self.clip_state(name, 'saved')
