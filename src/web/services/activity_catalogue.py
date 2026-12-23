"""Store small activity aggregates and index their recording views per library owner."""

from __future__ import annotations

import json
import secrets
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path

from ...domain.activity import ActivitySession, Event, Run, SourceLink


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

    def available(self, path: Path | None) -> bool:
        if path is None or path.name != self.name:
            return False
        try:
            stat = path.stat()
        except OSError:
            return False
        return (stat.st_size, stat.st_mtime_ns) == (self.size, self.modified)


def has_table(db, name: str) -> bool:
    """Read optional features without migrating a new or older catalogue."""
    return db is not None and db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _activity(document: str) -> ActivitySession:
    data = json.loads(document)
    data['date'] = date.fromisoformat(data['date'])
    runs = []
    for item in data.pop('runs'):
        sources = tuple(SourceLink(**s) for s in item.pop('sources'))
        runs.append(Run(**item, sources=sources))
    return ActivitySession(**data, runs=tuple(runs))


def _document(activity: ActivitySession) -> str:
    # Timing observations stay in versioned analysis artifacts.
    data = asdict(activity)
    for run in data['runs']:
        if run.pop('participants'):
            raise ValueError('Keep measured participants in the analysis result.')
    data['date'] = activity.date.isoformat()
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


class ActivityCatalogue:
    """One transaction owns the document, its version and any new source binding."""

    def __init__(self, home: Path):
        self.path = home / 'activities.sqlite3'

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
                db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
                if not write and not has_table(db, 'activities'):
                    # A first write may still be creating the catalogue.
                    yield None
                    return
                if write:
                    db.execute('CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, name TEXT, version INTEGER)')
                    db.execute('CREATE TABLE IF NOT EXISTS activities (id TEXT PRIMARY KEY, body TEXT, version INTEGER)')
                    db.execute('''CREATE TABLE IF NOT EXISTS recording_views (
                        id TEXT PRIMARY KEY, asset_id TEXT, name TEXT, size INTEGER,
                        modified INTEGER, first INTEGER, last INTEGER)''')
                    db.execute('''CREATE TABLE IF NOT EXISTS activity_trash (
                        id TEXT PRIMARY KEY, body TEXT NOT NULL, version INTEGER NOT NULL,
                        position INTEGER, bindings TEXT NOT NULL, removed TEXT DEFAULT CURRENT_TIMESTAMP)''')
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

    def activities(self, key: str | None = None) -> list[tuple[ActivitySession, int]]:
        with self.transaction() as db:
            if db is None:
                return []
            rows = db.execute('SELECT body, version FROM activities ORDER BY rowid DESC') if key is None else (
                db.execute('SELECT body, version FROM activities WHERE id=?', (key,))
            )
            try:
                return [(_activity(row['body']), row['version']) for row in rows]
            except (KeyError, ValueError, TypeError) as exc:
                raise CatalogueUnavailable('Could not read the activity record.') from exc

    def get(self, key: str) -> tuple[ActivitySession, int]:
        records = self.activities(key)
        if not records:
            raise NotFound('Session not found.')
        return records[0]

    def save(self, activity: ActivitySession, version: int | None = None, view: RecordingView | None = None):
        body = _document(activity)
        with self.transaction(write=True) as db:
            if activity.event_id is not None:
                if not db.execute('SELECT 1 FROM events WHERE id=?', (activity.event_id,)).fetchone():
                    raise NotFound('Event not found.')
            if version is None:
                db.execute('INSERT INTO activities VALUES (?, ?, 1)', (activity.id, body))
            else:
                updated = db.execute('UPDATE activities SET body=?, version=version+1 WHERE id=? AND version=?',
                                     (body, activity.id, version))
                if not updated.rowcount:
                    raise Conflict('This session changed. Reopen it before saving.')
            if view is not None:
                db.execute('''INSERT INTO recording_views VALUES
                    (:id, :asset_id, :name, :size, :modified, :first, :last)''', asdict(view))
        return (version or 0) + 1

    def trash_items(self) -> list[dict]:
        with self.transaction() as db:
            if db is None or not db.execute("SELECT 1 FROM sqlite_master WHERE name='activity_trash'").fetchone():
                return []
            items = []
            for row in db.execute('SELECT id, body, position, removed FROM activity_trash ORDER BY rowid DESC'):
                saved = _activity(row['body'])
                run = saved.runs[0] if row['position'] is not None else None
                items.append(dict(id=row['id'], session_id=saved.id, session_name=saved.name,
                                  date=saved.date, run_name=run.name if run else None,
                                  run_count=len(saved.runs), removed=row['removed']))
            return items

    def move_to_trash(self, session: ActivitySession, version: int, position: int | None):
        """Detach only the selected views. Files stay in their original directories."""
        entry = secrets.token_hex(12)
        with self.transaction(write=True) as db:
            if position is None:
                saved, remaining = session, None
                changed = db.execute('DELETE FROM activities WHERE id=? AND version=?', (session.id, version))
            else:
                runs = session.runs
                saved = replace(session, runs=(runs[position],))
                remaining = replace(session, runs=runs[:position] + runs[position + 1:])
                changed = db.execute('UPDATE activities SET body=?, version=version+1 WHERE id=? AND version=?',
                                     (_document(remaining), session.id, version))
            if not changed.rowcount:
                raise Conflict('This session changed. Reopen it before saving.')
            bindings = []
            for run in saved.runs:
                for source in run.sources:
                    row = db.execute('SELECT * FROM recording_views WHERE id=?', (source.id,)).fetchone()
                    if row is None or row['asset_id'] != source.asset_id:
                        raise CatalogueUnavailable('Missing recording view. Check the activity library.')
                    bindings.append(dict(row))
                    db.execute('DELETE FROM recording_views WHERE id=?', (source.id,))
            db.execute('INSERT INTO activity_trash (id, body, version, position, bindings) VALUES (?, ?, ?, ?, ?)',
                       (entry, _document(saved), version, position, json.dumps(bindings)))
        return entry, remaining

    def restore(self, entry: str) -> tuple[ActivitySession, int]:
        with self.transaction(write=True) as db:
            row = db.execute('SELECT * FROM activity_trash WHERE id=?', (entry,)).fetchone()
            if row is None:
                raise NotFound('This item is no longer in Trash.')
            saved = _activity(row['body'])
            index = row['position']
            if index is None:
                version = row['version'] + 1
                db.execute('INSERT INTO activities VALUES (?, ?, ?)', (saved.id, row['body'], version))
            else:
                # Merge into the latest parent so subsequent edits and new Runs survive.
                parent = db.execute('SELECT body, version FROM activities WHERE id=?', (saved.id,)).fetchone()
                if parent is None:
                    raise Conflict('Restore the session first.')
                current = _activity(parent['body'])
                runs = current.runs
                saved = replace(current, runs=runs[:index] + saved.runs + runs[index:])
                version = parent['version'] + 1
                db.execute('UPDATE activities SET body=?, version=? WHERE id=?',
                           (_document(saved), version, saved.id))
            db.executemany('''INSERT INTO recording_views VALUES
                (:id, :asset_id, :name, :size, :modified, :first, :last)''', json.loads(row['bindings']))
            db.execute('DELETE FROM activity_trash WHERE id=?', (entry,))
        return saved, version

    def view(self, key: str) -> RecordingView | None:
        with self.transaction() as db:
            if db is None:
                return None
            row = db.execute('SELECT * FROM recording_views WHERE id=?', (key,)).fetchone()
            return RecordingView(**row) if row else None

    def open_ended(self, view: RecordingView) -> bool:
        """Look up the saved endpoint only for a view that exceeds the visible timeline."""
        return any(link.id == view.id and link.asset_id == view.asset_id and link.end_frame is None
                   for activity, _ in self.activities() for run in activity.runs for link in run.sources)

    def run_details(self, session_ids: list[str], link_ids: list[str]) -> tuple[set[str], dict[str, RecordingView]]:
        """Use the Session index for timing and read only the requested recording bindings."""
        timing: set[str] = set()
        views: dict[str, RecordingView] = {}
        with self.transaction() as db:
            if has_table(db, 'practice_runs'):
                rows = db.execute('SELECT id FROM practice_runs WHERE session IN (SELECT value FROM json_each(?))',
                                  (json.dumps(session_ids),))
                timing = {row['id'] for row in rows}
            if link_ids and db is not None:
                rows = db.execute('SELECT * FROM recording_views WHERE id IN (SELECT value FROM json_each(?))',
                                  (json.dumps(link_ids),))
                views = {row['id']: RecordingView(**row) for row in rows}
        return timing, views
