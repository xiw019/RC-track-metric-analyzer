"""Own Session, Run and recording transactions for one library."""

from __future__ import annotations

import json
import secrets
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from ...domain.activity import ActivitySession, Event, Run, SourceLink
from . import activity_rows, catalogue_schema


# Timing evidence survives Trash. Only a visible Run under the original Session can expose it.
VISIBLE_RUNS = "practice_runs r JOIN visible_runs u ON u.id=r.id AND u.session=r.session"

_RUN_CLOCKS = """visible_runs r
    LEFT JOIN practice_runs p ON p.session=r.session AND p.id=r.id
    LEFT JOIN run_result_choices c ON c.session=r.session AND c.run=r.id"""

_RECORDINGS = """SELECT v.*, s.session, s.run, s.kind, s.asset_id AS source_asset,
    s.start_frame, s.end_frame, s.offset_s FROM recording_views v
    JOIN visible_sources s ON s.id=v.id"""


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


class CatalogueUnavailable(Exception):
    pass


@dataclass(frozen=True, slots=True)
class RecordingView:
    id: str
    asset_id: str
    name: str
    size: int
    modified: int
    first: int
    last: int

    def matches(self, link: SourceLink) -> bool:
        return (link.kind == 'video' and link.id == self.id and link.asset_id == self.asset_id
                and self.first == (link.start_frame or 0) and self.first < self.last
                and (link.end_frame is None or self.last == link.end_frame))

    def available(self, path: Path | None) -> bool:
        if path is None or path.name != self.name:
            return False
        try:
            stat = path.stat()
        except OSError:
            return False
        return (stat.st_size, stat.st_mtime_ns) == (self.size, self.modified)


@dataclass(frozen=True, slots=True)
class RunRecording:
    """The stable part of a recording's ownership, independent of names and display order."""

    session_id: str
    run_id: str
    link: SourceLink
    view: RecordingView

    def camera(self):
        return dict(asdict(self.link), name=self.view.name)


@dataclass(slots=True)
class RunInputs:
    live: bool
    choice: tuple[str, str, int] | None
    cameras: list[RunRecording] = field(default_factory=list)


class ActivityCatalogue:
    """All active reads use the same relational ownership and archive visibility rules."""

    def __init__(self, home: Path):
        self.path = home / 'run-library-v4.sqlite3'

    @contextmanager
    def transaction(self, *, write=False, timeout=3):
        if self.path.is_symlink():
            raise CatalogueUnavailable('Invalid activity catalogue location.')
        if not write and not self.path.exists():
            yield None
            return
        try:
            if write:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=timeout)) as db, db:
                db.row_factory = sqlite3.Row
                db.execute('PRAGMA foreign_keys=ON')
                db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
                if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='activities'").fetchone():
                    if not write:
                        yield None
                        return
                    catalogue_schema.install(db)
                yield db
        except (sqlite3.Error, OSError, json.JSONDecodeError) as exc:
            raise CatalogueUnavailable('Could not access the activity library.') from exc

    def events(self, *, timeout=3) -> list[dict]:
        with self.transaction(timeout=timeout) as db:
            if db is None:
                return []
            return [dict(row) for row in db.execute('SELECT * FROM events ORDER BY rowid DESC')]

    def save_event(self, event: Event, version: int | None = None) -> dict:
        with self.transaction(write=True) as db:
            if version is None:
                db.execute('INSERT INTO events VALUES (?, ?, 1)', (event.id, event.name))
            else:
                cursor = db.execute('UPDATE events SET name=?, version=version+1 WHERE id=? AND version=?',
                                    (event.name, event.id, version))
                if not cursor.rowcount:
                    if not db.execute('SELECT 1 FROM events WHERE id=?', (event.id,)).fetchone():
                        raise NotFound('Event not found.')
                    raise Conflict('This event changed. Reopen it before saving.')
        return dict(id=event.id, name=event.name, version=(version or 0) + 1)

    @staticmethod
    def _sessions(db, key=None):
        try:
            return activity_rows.sessions(db, key)
        except (KeyError, ValueError, TypeError) as exc:
            raise CatalogueUnavailable('Could not read the activity record.') from exc

    def activities(self, key: str | None = None) -> list[tuple[ActivitySession, int]]:
        with self.transaction() as db:
            return self._sessions(db, key)

    def map_sources(self):
        """Read reference labels and pins in display order, without constructing the Session tree."""
        with self.transaction() as db:
            if db is None:
                return []
            rows = db.execute("""SELECT v.*, s.kind, s.asset_id AS source_asset, s.start_frame, s.end_frame,
                s.offset_s, s.session, s.run, a.name AS visit, r.name AS outing
                FROM visible_sources s JOIN recording_views v ON v.id=s.id
                JOIN runs r ON r.id=s.run JOIN activities a ON a.id=s.session
                ORDER BY a.rowid DESC, r.position, s.position""")
            return [(row['visit'], row['outing'], _recording(row).view) for row in rows]

    def recordings(self, keys):
        with self.transaction() as db:
            return bound_recordings(db, keys)

    def snapshot(self, key=None, *, index=False, recovery=()):
        """Resolve parents, timing and pinned views together. Never hold SQLite open during media I/O."""
        with self.transaction() as db:
            summaries = activity_rows.summaries(db) if index else {}
            if index:
                if not summaries:
                    return {}, [], {}, {}
                # A job selected before the media probe must still own exactly that link.
                current = bound_recordings(db, [r.link.id for r in recovery])
                fallback = key if key in summaries else next(iter(summaries))
                key = next((r.session_id for r in recovery if current.get(r.link.id) == r), fallback)
            records = self._sessions(db, key)
            if key is not None and not records:
                raise NotFound('Session not found.')
            return summaries, records, *self.run_details(db, records)

    def _get(self, db, key):
        records = self._sessions(db, key)
        if not records:
            raise NotFound('Session not found.')
        return records[0]

    def get(self, key: str) -> tuple[ActivitySession, int]:
        with self.transaction() as db:
            return self._get(db, key)

    def session(self, db, key: str) -> ActivitySession:
        return self._get(db, key)[0]

    @staticmethod
    def append_run(db, session_id: str, run: Run):
        """Admit a live Run in the transaction that starts its timing journal."""
        if not db.execute('''UPDATE activities SET version=version+1 WHERE id=?
            AND EXISTS (SELECT 1 FROM visible_activities WHERE id=activities.id)''', (session_id,)).rowcount:
            raise NotFound('Session not found.')
        position = db.execute('SELECT COALESCE(MAX(position)+1,0) FROM runs WHERE session=?',
                              (session_id,)).fetchone()[0]
        activity_rows.insert_run(db, session_id, position, run)

    def save(self, activity: ActivitySession, version: int | None = None, view: RecordingView | None = None):
        with self.transaction(write=True) as db:
            if activity.event_id is not None:
                if not db.execute('SELECT 1 FROM events WHERE id=?', (activity.event_id,)).fetchone():
                    raise NotFound('Event not found.')
            if version is None:
                activity_rows.insert_session(db, activity, 1)
            else:
                if not activity_rows.update_session(db, activity, version):
                    raise Conflict('This session changed. Reopen it before saving.')
                activity_rows.sync_runs(db, activity, self.session(db, activity.id).runs)
            if view is not None:
                db.execute("""INSERT INTO recording_views VALUES
                    (:id, :asset_id, :name, :size, :modified, :first, :last)""", asdict(view))
        return (version or 0) + 1

    def trash_items(self) -> list[dict]:
        with self.transaction() as db:
            if db is None:
                return []
            return [dict(row) for row in db.execute('''SELECT t.id, t.session AS session_id,
                a.name AS session_name, a.date, u.name AS run_name, t.removed,
                CASE WHEN t.run IS NOT NULL THEN 1 ELSE
                    (SELECT count(*) FROM runs r WHERE r.session=t.session AND NOT EXISTS
                        (SELECT 1 FROM activity_trash hidden WHERE hidden.run=r.id)) END AS run_count
                FROM activity_trash t JOIN activities a ON a.id=t.session
                LEFT JOIN runs u ON u.id=t.run ORDER BY t.rowid DESC''')]

    def move_to_trash(self, session: ActivitySession, version: int, position: int | None):
        """Hide the selected tree without rewriting any Run, measurement or media binding."""
        entry = secrets.token_hex(12)
        with self.transaction(write=True) as db:
            current, actual = self._get(db, session.id)
            if actual != version or current != session:
                raise Conflict('This session changed. Reopen it before saving.')
            runs = current.runs
            run = runs[position].id if position is not None else None
            db.execute('INSERT INTO activity_trash (id, session, run) VALUES (?,?,?)', (entry, session.id, run))
            remaining = None
            if position is not None:
                db.execute('UPDATE activities SET version=version+1 WHERE id=?', (session.id,))
                remaining = replace(current, runs=runs[:position] + runs[position + 1:])
        return entry, remaining

    def restore(self, entry: str) -> tuple[ActivitySession, int]:
        with self.transaction(write=True) as db:
            row = db.execute('SELECT * FROM activity_trash WHERE id=?', (entry,)).fetchone()
            if row is None:
                raise NotFound('This item is no longer in Trash.')
            session = row['session']
            if row['run'] and not db.execute('SELECT 1 FROM visible_activities WHERE id=?', (session,)).fetchone():
                raise Conflict('Restore the session first.')
            db.execute('DELETE FROM activity_trash WHERE id=?', (entry,))
            db.execute('UPDATE activities SET version=version+1 WHERE id=?', (session,))
            return self._get(db, session)

    def recording(self, key: str) -> RunRecording | None:
        """Read the media index and the owning Run in one catalogue snapshot."""
        with self.transaction() as db:
            return self.bound_recording(db, key)

    @staticmethod
    def bound_recording(db, key):
        if db is None:
            return None
        row = db.execute(_RECORDINGS + ' WHERE v.id=?', (key,)).fetchone()
        return _recording(row) if row else None

    def view(self, key: str) -> RecordingView | None:
        source = self.recording(key)
        return source.view if source else None

    @staticmethod
    def result_inputs(db, session, run=None):
        """Read visible Runs, choices and ordered source bindings in the caller's snapshot."""
        if db is None:
            raise NotFound('Session not found.' if run is None else 'Run not found.')
        params = (session,) if run is None else (session, run)
        runs = db.execute(f"""SELECT r.id, p.id IS NOT NULL, c.source, c.revision, c.generation
            FROM {_RUN_CLOCKS} WHERE r.session=?""" + ('' if run is None else ' AND r.id=?') + ' ORDER BY r.position', params)
        inputs = {key: RunInputs(bool(live), (source, revision, generation) if source else None)
                  for key, live, source, revision, generation in runs}
        if run is not None and not inputs:
            raise NotFound('Run not found.')
        sql = _RECORDINGS + ' WHERE s.session=?' + ('' if run is None else ' AND s.run=?')
        for row in db.execute(sql + ' ORDER BY s.run, s.position', params):
            inputs[row['run']].cameras.append(_recording(row))
        return inputs

    @staticmethod
    def run_details(db, records):
        """Read only timing and recording bindings visible under the requested parents."""
        session_ids = [s.id for s, _ in records if s.runs]
        link_ids = [link.id for s, _ in records for run in s.runs for link in run.sources]
        timing = {}
        if session_ids:
            rows = db.execute(f"""SELECT r.session, r.id, p.id, c.source FROM {_RUN_CLOCKS}
                WHERE r.session IN (SELECT value FROM json_each(?))
                AND (p.id IS NOT NULL OR c.source IS NOT NULL)""", (json.dumps(session_ids),))
            for session, run, live, choice in rows:
                flags = timing[session, run] = {}
                if live:
                    flags['timing'] = True
                if choice:
                    flags['has_choice'] = True
        return timing, bound_recordings(db, link_ids)


def bound_recordings(db, keys: list[str]) -> dict[str, RunRecording]:
    if not keys or db is None:
        return {}
    rows = db.execute(_RECORDINGS + ' WHERE v.id IN (SELECT value FROM json_each(?))', (json.dumps(keys),))
    return {row['id']: _recording(row) for row in rows}


def _recording(row) -> RunRecording:
    view = RecordingView(row['id'], row['asset_id'], row['name'], row['size'], row['modified'],
                         row['first'], row['last'])
    try:
        link = SourceLink(row['id'], row['source_asset'], row['kind'], row['start_frame'],
                          row['end_frame'], row['offset_s'])
    except (TypeError, ValueError) as exc:
        raise CatalogueUnavailable('Invalid recording link. Check the activity library.') from exc
    if not view.matches(link):
        raise CatalogueUnavailable('Inconsistent recording ownership. Check the activity library.')
    return RunRecording(row['session'], row['run'], link, view)
