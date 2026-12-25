"""Commit live observations without rewriting the Session on every frame."""

from __future__ import annotations

import json
import logging
import secrets
import shutil
import time
from threading import Event, Lock

from ...analysis.timing import LIVE, Clock
from ...domain.activity import Run
from . import assignments, practice_identity as identity
from .activity_catalogue import VISIBLE_RUNS, CatalogueUnavailable, Conflict, NotFound
from .activity_workspace import ActivityWorkspace
from .live_measures import LiveMeasures
from .practice_writer import Measurements, PracticeWriter, save_summary
from .vehicle_directory import add_entry


log = logging.getLogger(__name__)


def _document(projection):
    return json.dumps(projection) if projection else None


class PracticeStore:
    """One capture writer per desktop library. All times use the input clock."""

    def __init__(self, workspace: ActivityWorkspace, session: str):
        self.workspace = workspace
        self.catalogue = workspace.catalogue
        self.session = session
        self.pending = []
        self._photos = {}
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
        # The writer uses it while a stream runs. Other threads use it only after a flush.
        self.measures = LiveMeasures()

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
        if batch.samples or batch.lap or batch.leaving:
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
            if db is None:
                return
            sessions = db.execute("""SELECT session FROM practice_runs WHERE reason IS NULL
                UNION SELECT session FROM practice_clips WHERE state='writing'""").fetchall()
        for key, in sessions:
            cls(workspace, key).prepare(recover_hidden=True)

    def prepare(self, *, recover_hidden=False):
        """Call under the camera lease before starting a new writer."""
        with self.catalogue.transaction(write=True) as db:
            if not recover_hidden:
                identity.require_session(db, self.session)
            db.execute("""UPDATE stints SET reason='interrupted' WHERE reason IS NULL
                AND run IN (SELECT id FROM practice_runs WHERE session=?)""", (self.session,))
            db.execute("UPDATE practice_runs SET reason='interrupted' WHERE session=? AND reason IS NULL",
                       (self.session,))
            clips = db.execute("""SELECT name, run FROM practice_clips
                WHERE session=? AND state='writing'""", (self.session,)).fetchall()
        for name, run in clips:
            try:
                if self.workspace.clip_path(name).is_file():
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

    def begin_run(self, scope, name=''):
        """Reserve the one Run of this capture before calibration. Empty intervals do not close it."""
        with self.catalogue.transaction(write=True) as db:
            if self.run or db.execute(f'SELECT 1 FROM {VISIBLE_RUNS} WHERE r.session=? AND r.reason IS NULL',
                                      (self.session,)).fetchone():
                raise Conflict('This Session already has an active Run.')
            name = name.strip() or self.catalogue.session(db, self.session).next_run_name()
            run = Run(secrets.token_hex(12), name)
            self.catalogue.append_run(db, self.session, run)
            db.execute('INSERT INTO practice_runs(id,session,started) VALUES(?,?,0)', (run.id, self.session))
        self.run, self.scope = run, scope

    def save_map(self, track):
        """Keep the overhead picture of a recognized view. Racing lines are drawn on it without a video."""
        with self.catalogue.transaction(write=True) as db:
            db.execute('INSERT OR IGNORE INTO track_maps(id, session, circuit, jpeg) VALUES(?,?,?,?)',
                       (track.id, self.session, _document(track.circuit), track.jpeg))

    def end_run(self, reason):
        if self.run:
            with self.catalogue.transaction(write=True) as db:
                for stint in self.measures.align(db):
                    save_summary(db, stint)
                db.execute('UPDATE stints SET reason=? WHERE run=? AND reason IS NULL', (reason, self.run.id))
                db.execute('UPDATE practice_runs SET reason=? WHERE id=? AND reason IS NULL', (reason, self.run.id))

    def admit(self, at, vehicle=None, profile=None, *, review=False):
        self.flush()
        run = self.run.id
        stint = secrets.token_hex(12)
        with self.catalogue.transaction(write=True) as db:
            if not db.execute(
                    f'SELECT 1 FROM {VISIBLE_RUNS} WHERE r.id=? AND r.session=? AND r.reason IS NULL',
                    (run, self.session)).fetchone():
                raise Conflict('This Run is no longer active.')
            method = 'review' if review else 'new'
            if vehicle is None:
                car, vehicle = add_entry(db, self.session)
            else:
                method = 'recall'
                entry = db.execute('SELECT vehicle_id FROM practice_entries WHERE session=? AND number=?',
                                   (self.session, vehicle)).fetchone()
                if not entry:
                    raise NotFound('Car not found.')
                car = entry[0]
                if db.execute("""SELECT 1 FROM stints s JOIN current_assignments a ON a.car=s.id
                        WHERE s.run=? AND a.vehicle=? AND (s.reason IS NULL OR s.seen>=?)""",
                              (run, car, at)).fetchone():
                    raise Conflict('This car was already on track at that time.')
            db.execute("""INSERT INTO stints(id, run, started, seen, profile, projection, shell)
                VALUES(?,?,?,?,?,?,(SELECT COALESCE(MAX(event), 0) FROM vehicle_shells))""",
                       (stint, run, at, at, json.dumps(profile), _document(self.projection)))
            assignments.record(db, self.session, stint, assignments.Decision(car, review=method == 'review'))
            identity.add_segment(db, stint, at, method)
        return stint, vehicle

    def resume(self, stint, at):
        """Add a boundary only after all earlier observations are committed."""
        self.flush()
        with self.catalogue.transaction(write=True) as db:
            if not db.execute(f"""SELECT 1 FROM {identity.VISIBLE_STINTS}
                    WHERE s.id=? AND s.reason IS NULL AND r.session=? AND s.seen<?""",
                    (stint, self.session, at)).fetchone():
                raise Conflict('This Stint cannot accept another observation track.')
            identity.add_segment(db, stint, at, 'resume')
            db.execute('UPDATE stints SET seen=? WHERE id=?', (at, stint))

    def retime(self, finish, projection):
        """Measure the laps of this Run and view again from the saved positions and another line.

        Return the clock and the laps of every Stint, so that open Stints continue from them.
        """
        self.flush()
        timed = {}
        with self.catalogue.transaction(write=True) as db:
            view = projection and projection['id']
            stints = db.execute("""SELECT id FROM stints
                WHERE run=? AND json_extract(projection, '$.id') IS ?""", (self.run.id, view)).fetchall()
            for stint, in stints:
                clock, laps = Clock(finish, LIVE), []
                # A resumed car never continues the lap from before its absence.
                resumed = [row[0] for row in db.execute(
                    'SELECT started FROM stint_segments WHERE stint=? ORDER BY started DESC', (stint,))][:-1]
                for at, x, y in db.execute("""SELECT at, x+width/2, y+height/2 FROM positions
                        WHERE stint=? ORDER BY at""", (stint,)):
                    restart = False
                    while resumed and at >= resumed[-1]:
                        resumed.pop()
                        restart = True
                    lap = clock.observe(at, (x, y), restart=restart)
                    if lap and lap.whole:
                        laps.append(lap)
                db.execute('DELETE FROM passages WHERE stint=?', (stint,))
                db.execute('UPDATE stints SET projection=? WHERE id=?', (_document(projection), stint))
                db.executemany('INSERT INTO passages(stint, number, at, duration) VALUES(?,?,?,?)',
                               [(stint, n, lap.at, lap.duration) for n, lap in enumerate(laps, 1)])
                save_summary(db, stint, peak_g=self.measures.retime(db, stint, laps))
                timed[stint] = clock, laps
        self.projection = projection
        return timed

    def sample(self, stint, at, box):
        self.pending.append((stint, at, *box))
        if len(self.pending) >= 600:
            self.flush(wait=False)

    def capture_photo(self, stint, jpeg, at=None, camera=None):
        self._photos[stint] = (stint, jpeg, at, identity.photo_camera(camera))

    def checkpoint(self, at):
        if self.writer:
            self.writer.check()
        if self.pending and (self.last_flush is None or at < self.last_flush or at - self.last_flush >= 1):
            self.flush(wait=False)

    def flush(self, *, lap=None, motion=(), leaving=(), reason=None, wait=True):
        if not (self.pending or self._photos or lap or leaving):
            if self.writer and wait:
                self.writer.check(wait=True)
            return
        batch = Measurements(tuple(self.pending), lap, tuple(motion), tuple(leaving), reason,
                             tuple(self._photos.values()), self.measures)
        if self.writer:
            self.writer.submit(batch, wait=wait or bool(lap or leaving))
        else:
            with self.catalogue.transaction(write=True) as db:
                limited = batch.apply(db)
            self._committed(batch)
            if limited:
                self._photo_limit_reached.set()
        if self.pending:
            self.last_flush = self.pending[-1][1]
            self.pending.clear()
        self._photos.clear()

    def profiles(self):
        with self.catalogue.transaction() as db:
            return identity.recall_profiles(db, self.session)

    def reserve(self, run, at):
        name = f'{secrets.token_hex(8)}_Practice.mp4'
        with self.catalogue.transaction(write=True) as db:
            db.execute("""INSERT INTO practice_clips(name,session,run,started,state)
                VALUES(?,?,?,?,'writing')""", (name, self.session, run, at))
        return self.workspace.clip_path(name)

    def clip_state(self, name, state):
        with self.catalogue.transaction(write=True) as db:
            db.execute('UPDATE practice_clips SET state=? WHERE session=? AND name=?',
                       (state, self.session, name))

    def publish(self, name, run):
        # A retry after a crash returns the same recording view.
        asset = self.workspace.store.asset_id(name)
        _, version = self.catalogue.get(self.session)
        self.workspace.attach(self.session, run, asset, None, None, version)
        self.clip_state(name, 'saved')
