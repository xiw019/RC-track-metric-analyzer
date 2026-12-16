"""Store small activity aggregates and index their recording views per library owner."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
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
    def transaction(self, *, write=False):
        if self.path.is_symlink():
            raise CatalogueUnavailable('Invalid activity catalogue location.')
        if not write and not self.path.exists():
            yield None
            return
        try:
            if write:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
                db.row_factory = sqlite3.Row
                db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
                if not write and not db.execute("SELECT 1 FROM sqlite_master WHERE name='activities'").fetchone():
                    # A first write may still be creating the catalogue.
                    yield None
                    return
                if write:
                    db.execute('CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, name TEXT, version INTEGER)')
                    db.execute('CREATE TABLE IF NOT EXISTS activities (id TEXT PRIMARY KEY, body TEXT, version INTEGER)')
                    db.execute('''CREATE TABLE IF NOT EXISTS recording_views (
                        id TEXT PRIMARY KEY, asset_id TEXT, name TEXT, size INTEGER,
                        modified INTEGER, first INTEGER, last INTEGER)''')
                yield db
        except (sqlite3.Error, OSError, json.JSONDecodeError) as exc:
            raise CatalogueUnavailable('Could not access the activity library.') from exc

    def events(self) -> list[dict]:
        with self.transaction() as db:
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

    def view(self, key: str) -> RecordingView | None:
        with self.transaction() as db:
            if db is None:
                return None
            row = db.execute('SELECT * FROM recording_views WHERE id=?', (key,)).fetchone()
            return RecordingView(**row) if row else None

    def views(self) -> dict[str, RecordingView]:
        with self.transaction() as db:
            if db is None:
                return {}
            return {row['id']: RecordingView(**row) for row in db.execute('SELECT * FROM recording_views')}
