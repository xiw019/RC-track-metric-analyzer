"""Own Session, Run and recording transactions for one library."""

from __future__ import annotations

import json
import secrets
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path

from ...domain.activity import ActivitySession, Event, Run, SourceLink
from . import activity_rows


# Timing evidence survives Trash. Only a visible Run under the original Session can expose it.
VISIBLE_RUNS = """practice_runs r JOIN runs u ON u.id=r.id AND u.session=r.session
    JOIN activities a ON a.id=r.session"""

_RECORDINGS = """SELECT v.*, u.session, u.id AS run, s.kind, s.asset_id AS source_asset,
    s.start_frame, s.end_frame, s.offset_s FROM recording_views v
    JOIN run_sources s ON s.id=v.id JOIN runs u ON u.id=s.run JOIN activities a ON a.id=u.session"""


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


def has_table(db, name: str) -> bool:
    """Read optional features without migrating a new or older catalogue."""
    return db is not None and db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _trashed_session(document: str) -> ActivitySession:
    data = json.loads(document)
    data['date'] = date.fromisoformat(data['date'])
    runs = []
    for item in data.pop('runs'):
        sources = tuple(SourceLink(**s) for s in item.pop('sources'))
        runs.append(Run(**item, sources=sources))
    return ActivitySession(**data, runs=tuple(runs))


def _snapshot(activity: ActivitySession) -> str:
    # Timing observations stay in versioned analysis artifacts.
    data = asdict(activity)
    data['date'] = activity.date.isoformat()
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


class ActivityCatalogue:
    """Only Trash holds snapshots. All active reads use the same relational ownership chain."""

    def __init__(self, home: Path):
        self.path = home / 'run-library.sqlite3'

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
                if not has_table(db, 'activities'):
                    if not write:
                        yield None
                        return
                    activity_rows.install(db)
                if write and not has_table(db, 'run_result_choices'):
                    activity_rows.install_result_choices(db)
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

    def recordings(self, keys):
        with self.transaction() as db:
            return _recordings(db, keys)

    def snapshot(self, key=None, *, index=False, recovery=()):
        """Resolve parents, timing and pinned views together. Never hold SQLite open during media I/O."""
        with self.transaction() as db:
            summaries = activity_rows.summaries(db) if index else {}
            if index:
                if not summaries:
                    return {}, [], set(), {}
                # A job selected before the media probe must still own exactly that link.
                current = _recordings(db, [r.link.id for r in recovery])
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
        if not db.execute('UPDATE activities SET version=version+1 WHERE id=?', (session_id,)).rowcount:
            raise NotFound('Session not found.')
        position = db.execute('SELECT COALESCE(MAX(position)+1,0) FROM runs WHERE session=?',
                              (session_id,)).fetchone()[0]
        activity_rows.insert_run(db, session_id, position, run)

    def _update(self, db, activity, version, previous=None):
        if not activity_rows.update_session(db, activity, version):
            raise Conflict('This session changed. Reopen it before saving.')
        if previous is None:
            previous = self.session(db, activity.id)
        activity_rows.sync_runs(db, activity, previous.runs)

    def save(self, activity: ActivitySession, version: int | None = None, view: RecordingView | None = None):
        with self.transaction(write=True) as db:
            if activity.event_id is not None:
                if not db.execute('SELECT 1 FROM events WHERE id=?', (activity.event_id,)).fetchone():
                    raise NotFound('Event not found.')
            if version is None:
                activity_rows.insert_session(db, activity, 1)
            else:
                self._update(db, activity, version)
            if view is not None:
                db.execute("""INSERT INTO recording_views VALUES
                    (:id, :asset_id, :name, :size, :modified, :first, :last)""", asdict(view))
        return (version or 0) + 1

    def trash_items(self) -> list[dict]:
        with self.transaction() as db:
            if db is None or not db.execute("SELECT 1 FROM sqlite_master WHERE name='activity_trash'").fetchone():
                return []
            items = []
            for row in db.execute('SELECT id, body, position, removed FROM activity_trash ORDER BY rowid DESC'):
                saved = _trashed_session(row['body'])
                run = saved.runs[0] if row['position'] is not None else None
                items.append(dict(id=row['id'], session_id=saved.id, session_name=saved.name,
                                  date=saved.date, run_name=run.name if run else None,
                                  run_count=len(saved.runs), removed=row['removed']))
            return items

    def move_to_trash(self, session: ActivitySession, version: int, position: int | None):
        """Detach only the selected views. Files stay in their original directories."""
        entry = secrets.token_hex(12)
        with self.transaction(write=True) as db:
            current, actual = self._get(db, session.id)
            if actual != version or current != session:
                raise Conflict('This session changed. Reopen it before saving.')
            saved, remaining = session, None
            if position is not None:
                runs = session.runs
                saved = replace(session, runs=(runs[position],))
                remaining = replace(session, runs=runs[:position] + runs[position + 1:])
            links = [link for run in saved.runs for link in run.sources]
            sources = _recordings(db, [link.id for link in links])
            if len(sources) != len(links):
                raise CatalogueUnavailable('Missing recording view. Check the activity library.')
            bindings = [asdict(source.view) for source in sources.values()]
            if remaining is None:
                db.execute('DELETE FROM activities WHERE id=?', (session.id,))
            else:
                self._update(db, remaining, version, current)
            db.execute('INSERT INTO activity_trash (id, body, version, position, bindings) VALUES (?, ?, ?, ?, ?)',
                       (entry, _snapshot(saved), version, position, json.dumps(bindings)))
        return entry, remaining

    def restore(self, entry: str) -> tuple[ActivitySession, int]:
        with self.transaction(write=True) as db:
            row = db.execute('SELECT * FROM activity_trash WHERE id=?', (entry,)).fetchone()
            if row is None:
                raise NotFound('This item is no longer in Trash.')
            saved = _trashed_session(row['body'])
            index = row['position']
            if index is None:
                version = row['version'] + 1
                activity_rows.insert_session(db, saved, version)
            else:
                # Merge into the latest parent so subsequent edits and new Runs survive.
                try:
                    current, version = self._get(db, saved.id)
                except NotFound as exc:
                    raise Conflict('Restore the session first.') from exc
                runs = current.runs
                saved = replace(current, runs=runs[:index] + saved.runs + runs[index:])
                self._update(db, saved, version, current)
                version += 1
            db.executemany('''INSERT INTO recording_views VALUES
                (:id, :asset_id, :name, :size, :modified, :first, :last)''', json.loads(row['bindings']))
            db.execute('DELETE FROM activity_trash WHERE id=?', (entry,))
        return saved, version

    def recording(self, key: str) -> RunRecording | None:
        """Read the media index and the owning Run in one catalogue snapshot."""
        with self.transaction() as db:
            if db is None:
                return None
            row = db.execute(_RECORDINGS + ' WHERE v.id=?', (key,)).fetchone()
            return _recording(row) if row else None

    def view(self, key: str) -> RecordingView | None:
        source = self.recording(key)
        return source.view if source else None

    @staticmethod
    def result_sources(db, session: str, run: str):
        """The Run must be visible under this Session, including during a change of result."""
        if db is None or not db.execute(
                'SELECT 1 FROM runs u JOIN activities a ON a.id=u.session WHERE u.session=? AND u.id=?',
                (session, run)).fetchone():
            raise NotFound('Run not found.')
        live = has_table(db, 'practice_runs') and db.execute(
            'SELECT 1 FROM practice_runs WHERE session=? AND id=?', (session, run)).fetchone() is not None
        rows = db.execute(_RECORDINGS + ' WHERE u.session=? AND u.id=? ORDER BY s.position', (session, run))
        return live, [_recording(row) for row in rows]

    @staticmethod
    def run_details(db, records):
        """Read only timing and recording bindings visible under the requested parents."""
        session_ids = [s.id for s, _ in records if s.runs]
        link_ids = [link.id for s, _ in records for run in s.runs for link in run.sources]
        timing = set()
        if session_ids and has_table(db, 'practice_runs'):
            rows = db.execute(f"""SELECT r.session, r.id FROM {VISIBLE_RUNS}
                WHERE r.session IN (SELECT value FROM json_each(?))""", (json.dumps(session_ids),))
            timing = {(row['session'], row['id']) for row in rows}
        return timing, _recordings(db, link_ids)


def _recordings(db, keys: list[str]) -> dict[str, RunRecording]:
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
