"""Commit live observations without rewriting the Session on every frame."""

from __future__ import annotations

import json
import logging
import secrets
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Lock

from ...domain.activity import Run
from . import practice_identity as identity
from .activity_catalogue import VISIBLE_RUNS, CatalogueUnavailable, Conflict, NotFound, has_table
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
        self._photo_sources = {}
        self._photo_limit_reached = Event()
        self.unlinked_clips = []
        self.last_flush = None
        self.saved_at = None
        self._space_lock = Lock()
        self._free_bytes = None
        self._check_space_at = 0.
        self.writer = None
        self.run = None
        self.scope = None
        self.projection = None

    @property
    def photo_limit_reached(self):
        return self._photo_limit_reached.is_set()

    def free_bytes(self):
        """Status polls only. A slow volume must never hold up the capture writer."""
        with self._space_lock:
            if time.monotonic() >= self._check_space_at:
                try:
                    self._free_bytes = shutil.disk_usage(self.catalogue.path.parent).free
                except OSError:
                    self._free_bytes = None
                self._check_space_at = time.monotonic() + 5
            return self._free_bytes

    def _committed(self, batch):
        # last_flush is an input timestamp at submission, not proof of a commit.
        if batch.samples or batch.lap or batch.leaving or batch.run:
            self.saved_at = time.time()

    def start_stream(self):
        if self.writer is not None:
            raise RuntimeError('Practice writer already started.')
        self.writer = PracticeWriter(self.catalogue.path, photo_limit_reached=self._photo_limit_reached,
                                     on_commit=self._committed)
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
        with self.catalogue.transaction(write=True) as db:
            self._session(db)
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
        return has_table(db, 'practice_runs')

    def _session(self, db):
        if db is None or not db.execute('SELECT 1 FROM activities WHERE id=?', (self.session,)).fetchone():
            raise NotFound('Session not found.')

    def _start_run(self, db, at, marks, name=''):
        name = name.strip() or self.catalogue.session(db, self.session).next_run_name()
        run = Run(secrets.token_hex(12), name)
        self.catalogue.append_run(db, self.session, run)
        db.execute('INSERT INTO practice_runs(id,session,started,marks) VALUES(?,?,?,?)',
                   (run.id, self.session, at, json.dumps(marks)))
        return run

    def begin_run(self, scope, name=''):
        """Reserve one Run before calibration. Empty intervals do not close it."""
        with self.catalogue.transaction(write=True) as db:
            if self.run or db.execute(f'SELECT 1 FROM {VISIBLE_RUNS} WHERE r.session=? AND r.reason IS NULL',
                                      (self.session,)).fetchone():
                raise Conflict('This Session already has an active Run.')
            run = self._start_run(db, 0., dict(scope=scope), name)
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
            if run is None:
                run = self._start_run(db, at, marks).id
            elif not db.execute(
                    f'SELECT 1 FROM {VISIBLE_RUNS} WHERE r.id=? AND r.session=? AND r.reason IS NULL',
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
            if not db.execute(f"""SELECT 1 FROM {identity.VISIBLE_STINTS}
                    WHERE s.id=? AND s.reason IS NULL AND r.session=? AND s.seen<?""",
                    (stint, self.session, at)).fetchone():
                raise Conflict('This Stint cannot accept another observation track.')
            identity.add_track(db, stint, at, 'resume', profile)
            db.execute('UPDATE stints SET seen=? WHERE id=?', (at, stint))

    def sample(self, stint, at, box):
        self.pending.append((stint, at, *box))
        if len(self.pending) >= 600:
            self.flush(wait=False)

    def capture_photo(self, stint, jpeg, at, camera=None):
        self.photos[stint] = jpeg
        self._photo_sources[stint] = (jpeg, at, identity.photo_camera(camera))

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
        # A legacy caller can overwrite a winning crop with raw bytes before flush.
        sources = tuple((key, at, camera) for key, (jpeg, at, camera) in self._photo_sources.items()
                        if self.photos.get(key) is jpeg)
        batch = Measurements(tuple(self.pending), lap, tuple(leaving), reason, None if self.run else run,
                             tuple(self.photos.items()), sources)
        if self.writer:
            self.writer.submit(batch, wait=wait or bool(lap or leaving or run))
        else:
            with self.catalogue.transaction(write=True) as db:
                limited = batch.apply(db)
            self._committed(batch)
            if limited:
                self._photo_limit_reached.set()
        if self.pending:
            self.last_flush = self.pending[-1][1]
            self.pending.clear()
        self.photos.clear()
        self._photo_sources.clear()

    def next_vehicle(self, db):
        return db.execute("""SELECT COALESCE(MAX(number),0)+1 FROM (
            SELECT vehicle AS number, run FROM stints UNION ALL
            SELECT previous, run FROM assignments JOIN stints ON stints.id=assignments.stint
            ) JOIN practice_runs r ON r.id=run WHERE r.session=?""", (self.session,)).fetchone()[0]

    def profiles(self):
        with self.catalogue.transaction() as db:
            return identity.recall_profiles(db, self.session)

    @contextmanager
    def assignment_batch(self):
        with self.catalogue.transaction(write=True) as db:
            self._session(db)
            if not self._has_timing(db):
                raise NotFound('Stint not found.')
            identity.prepare_changes(db)
            yield db

    def assign(self, stint, previous, vehicle):
        with self.assignment_batch() as db:
            self.assign_stint(db, stint, previous, vehicle)

    def editable_stint(self, db, stint, revision):
        row = identity.visible_stint(db, self.session, stint)
        if row['reason'] is None or (revision is not None and db.execute(
                'SELECT count(*) FROM assignments WHERE stint=?', (stint,)).fetchone()[0] != revision):
            raise Conflict('Refresh the vehicle library and try again.')
        return row

    def assign_stint(self, db, stint, previous, vehicle, *, revision=None, known_entry=False, learn=True, undo=False):
        row = self.editable_stint(db, stint, revision)
        if row['vehicle'] != previous:
            raise Conflict('Reopen the completed Stint before assigning a car.')
        if vehicle is None:
            vehicle = self.next_vehicle(db)
            identity.add_entry(db, self.session, vehicle)
        elif not known_entry and not db.execute(f"""SELECT 1 FROM {identity.VISIBLE_STINTS}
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

    def laps(self, before=None, limit=25):
        """Page committed passages, including open Stints, in one read snapshot."""
        with self.catalogue.transaction() as db:
            self._session(db)
            if not self._has_timing(db):
                return dict(laps=[], more=False)
            visible = f'SELECT r.id, u.name FROM {VISIBLE_RUNS} WHERE r.session=:session'
            if not db.execute(visible + ' LIMIT 1', dict(session=self.session)).fetchone():
                return dict(laps=[], more=False)
            name = 'NULL'
            if has_table(db, 'vehicle_names') and has_table(db, 'practice_entries'):
                name = """(SELECT n.name FROM practice_entries e JOIN vehicle_names n USING(vehicle_id)
                    WHERE e.session=:session AND e.number=s.vehicle)"""
            # Keep the reverse rowid seek outermost. Starting at Stints would
            # collect and sort the entire session before returning the first page.
            rows = db.execute(f"""WITH visible AS ({visible})
                SELECT p.rowid AS cursor, s.run, visible.name AS run_name, p.stint, s.started,
                    s.vehicle, {name} AS name, p.number, p.duration
                FROM passages p CROSS JOIN stints s ON s.id=p.stint
                CROSS JOIN visible ON visible.id=s.run
                WHERE p.rowid<=:last
                ORDER BY p.rowid DESC LIMIT :size""",
                dict(last=before-1 if before is not None else 2**63-1,
                     session=self.session, size=limit+1)).fetchall()
        return dict(laps=[dict(row) for row in rows[:limit]], more=len(rows) > limit)

    def _history(self, db):
        self._session(db)
        if not self._has_timing(db):
            return []
        rows = db.execute(f"""SELECT s.id, s.run, s.vehicle, s.started, s.seen, s.reason, r.created,
            e.id AS entry_id, e.vehicle_id FROM {identity.VISIBLE_STINTS}
            JOIN practice_entries e ON e.session=r.session AND e.number=s.vehicle
            WHERE r.session=? ORDER BY s.rowid""", (self.session,))
        return identity.describe(db, rows)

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
            asset = self.workspace.store.asset_id(name)
            _, version = self.catalogue.get(self.session)
            self.workspace.attach(self.session, run, asset, None, None, version)
        self.clip_state(name, 'saved')
