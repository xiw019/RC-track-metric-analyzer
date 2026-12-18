"""Commit live observations without rewriting the Session on every frame."""

from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path

from ...domain.activity import Run
from .activity_catalogue import Conflict, NotFound, _activity, _document
from .activity_workspace import ActivityWorkspace


class PracticeStore:
    """One capture writer per desktop library. All times use the input clock."""

    def __init__(self, workspace: ActivityWorkspace, session: str):
        self.workspace = workspace
        self.catalogue = workspace.catalogue
        self.session = session
        self.pending = []
        self.last_flush = None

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
                PRIMARY KEY(stint, at))""")
            db.execute("""CREATE TABLE IF NOT EXISTS practice_clips (
                name TEXT PRIMARY KEY, session TEXT, run TEXT, started REAL,
                created TEXT DEFAULT CURRENT_TIMESTAMP, state TEXT)""")
            db.execute("CREATE INDEX IF NOT EXISTS run_session ON practice_runs(session)")
            db.execute("CREATE INDEX IF NOT EXISTS stint_run ON stints(run)")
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
            if self.target(name).is_file():
                self.publish(name, run)
            else:
                self.clip_state(name, 'interrupted')

    def admit(self, run, at, marks, vehicle=None, profile=None):
        stint = secrets.token_hex(12)
        with self.catalogue.transaction(write=True) as db:
            row = db.execute('SELECT body FROM activities WHERE id=?', (self.session,)).fetchone()
            if not row:
                raise NotFound('Session not found.')
            activity = _activity(row[0])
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
            if vehicle is None:
                vehicle = db.execute("""SELECT COALESCE(MAX(vehicle),0)+1 FROM stints
                    JOIN practice_runs r ON r.id=stints.run WHERE r.session=?""", (self.session,)).fetchone()[0]
            db.execute('INSERT INTO stints VALUES(?,?,?,?,?,?,NULL)',
                       (stint, run, vehicle, at, at, json.dumps(profile)))
        return run, stint, vehicle

    def sample(self, stint, at, box):
        self.pending.append((stint, at, *box))
        if self.last_flush is None or at - self.last_flush >= 1 or len(self.pending) >= 600:
            self.flush()

    def flush(self, *, lap=None, leaving=(), reason=None, run=None):
        if not (self.pending or lap or leaving or run):
            return
        with self.catalogue.transaction(write=True) as db:
            if self.pending:
                db.executemany('INSERT INTO positions VALUES(?,?,?,?,?,?)', self.pending)
                latest = {row[0]: row[1] for row in self.pending}
                db.executemany('UPDATE stints SET seen=? WHERE id=?', [(t, k) for k, t in latest.items()])
            if lap:
                db.execute('INSERT INTO passages VALUES(?,?,?,?)', lap)
            db.executemany('UPDATE stints SET reason=? WHERE id=? AND reason IS NULL',
                           [(reason, key) for key in leaving])
            if run:
                db.execute('UPDATE practice_runs SET reason=? WHERE id=? AND reason IS NULL', (reason, run))
        if self.pending:
            self.last_flush = self.pending[-1][1]
            self.pending.clear()

    def history(self):
        activity, _ = self.catalogue.get(self.session)
        visible = {run.id for run in activity.runs}
        with self.catalogue.transaction() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='practice_runs'").fetchone():
                return []
            rows = db.execute("""SELECT s.id, s.run, s.vehicle, s.started, s.seen, s.reason, r.created
                FROM stints s JOIN practice_runs r ON s.run=r.id WHERE r.session=? ORDER BY s.rowid""",
                              (self.session,))
            return [dict(row, laps=[dict(lap) for lap in db.execute(
                'SELECT number,at,duration FROM passages WHERE stint=? ORDER BY number', (row['id'],))])
                    for row in rows if row['run'] in visible]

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
