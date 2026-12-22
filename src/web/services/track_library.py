"""An owner scoped catalogue of venues, layouts and immutable metric outlines."""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass

from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

from ...core.drivable import DriveMask, islands_overlap
from ...domain.registration import Registration
from ...domain.track_library import DigitalTrack, TrackLayout, TrackRevision
from .recording_store import RecordingStore
from .track_observation import recording_floor


_SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    id TEXT PRIMARY KEY, name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS layouts (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, track TEXT NOT NULL REFERENCES tracks
);
CREATE TABLE IF NOT EXISTS revisions (
    id TEXT PRIMARY KEY, layout TEXT NOT NULL REFERENCES layouts,
    number INTEGER NOT NULL, body TEXT NOT NULL, UNIQUE (layout, number)
);
CREATE TABLE IF NOT EXISTS registrations (
    id TEXT PRIMARY KEY, revision TEXT NOT NULL REFERENCES revisions,
    video TEXT NOT NULL, body TEXT NOT NULL, saved TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS floor_references (
    id TEXT PRIMARY KEY, body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS live_finishes (
    scope TEXT NOT NULL, device TEXT NOT NULL, body TEXT NOT NULL,
    PRIMARY KEY (scope, device)
);
CREATE TABLE IF NOT EXISTS match_decisions (
    id TEXT PRIMARY KEY, session TEXT, source TEXT, body TEXT NOT NULL,
    saved TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS match_history ON match_decisions (session, source);
CREATE INDEX IF NOT EXISTS registration_history ON registrations (revision, video);
"""
_revision = TypeAdapter(TrackRevision)
_registration = TypeAdapter(Registration)


@dataclass(frozen=True)
class MapSource:
    video_id: str
    source_key: str
    calibration_digest: str
    stamp: tuple[int, int]
    mask: DriveMask | None
    asset_id: str
    interval: tuple[int, int] | None


def check_islands(mask: DriveMask):
    for index, ring in enumerate(mask.holes):
        for other in mask.holes[:index]:
            if islands_overlap(ring, other):
                raise HTTPException(422, 'Exclusions cannot touch or overlap.')


class TrackLibrary:
    def __init__(self, store: RecordingStore):
        self.store = store

    @contextmanager
    def _open(self, owner: str, *, write=False):
        path = self.store.data_root / 'users' / owner / 'tracks.sqlite3'
        try:
            if path.is_symlink():
                raise HTTPException(409, 'Invalid track catalogue location.')
            if not write and not path.exists():
                yield None
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('PRAGMA foreign_keys = ON')
                if write:
                    # Reserve the writer before assigning the next layout revision.
                    db.executescript('BEGIN IMMEDIATE;\n' + _SCHEMA)
                else:
                    db.execute('BEGIN')
                yield db
        except (sqlite3.Error, OSError, ValidationError) as exc:
            raise HTTPException(500, 'Could not read or save the track library.') from exc

    @staticmethod
    def _tracks(db: sqlite3.Connection, key: str | None = None) -> list[DigitalTrack]:
        revisions = {}
        for layout, body in db.execute(
            'SELECT layout, body FROM revisions WHERE layout IN '
            '(SELECT id FROM layouts WHERE ? IS NULL OR track = ?) ORDER BY number', (key, key)
        ):
            revisions.setdefault(layout, []).append(_revision.validate_json(body))
        layouts = {}
        for track, lid, name in db.execute(
            'SELECT track, id, name FROM layouts WHERE ? IS NULL OR track = ? ORDER BY rowid', (key, key)
        ):
            layout = TrackLayout(lid, name, tuple(revisions.get(lid, ())))
            layouts.setdefault(track, []).append(layout)
        return [
            DigitalTrack(tid, name, tuple(layouts.get(tid, ())))
            for tid, name in db.execute(
                'SELECT id, name FROM tracks WHERE ? IS NULL OR id = ? ORDER BY rowid', (key, key)
            )
        ]

    def list_tracks(self, owner: str) -> list[DigitalTrack]:
        with self._open(owner) as db:
            return self._tracks(db) if db else []

    def live_finish(self, owner: str, scope: str, device: str) -> dict | None:
        with self._open(owner) as db:
            if not db or not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_finishes'"
            ).fetchone():
                return None
            row = db.execute('SELECT body FROM live_finishes WHERE scope=? AND device=?',
                             (scope, device)).fetchone()
            if not row:
                return None
            marks = json.loads(row[0])
            if marks.get('source') != self._finish_source(db, scope):
                return None
            return marks

    @staticmethod
    def _finish_source(db, scope):
        row = db.execute('SELECT body FROM floor_references WHERE id=?', (scope,)).fetchone()
        return json.loads(row[0])['source'] if row else None

    def save_live_finish(self, owner: str, scope: str, device: str | None, marks: dict):
        """Commit the live reference and its camera projection in one transaction."""
        values = dict(marks)
        reference = values.pop('reference', None)
        with self._open(owner, write=True) as db:
            if reference:
                body = json.dumps(reference, allow_nan=False)
                # Scoped keys are distinct from immutable revision and Session snapshots.
                db.execute('INSERT OR REPLACE INTO floor_references VALUES (?, ?)', (scope, body))
                db.execute('INSERT OR IGNORE INTO floor_references VALUES (?, ?)', (reference['session'], body))
            if device:
                values['source'] = self._finish_source(db, scope)
                db.execute('INSERT OR REPLACE INTO live_finishes VALUES (?, ?, ?)',
                           (scope, device, json.dumps(values, allow_nan=False)))

    def revision(self, owner: str, revision_id: str) -> TrackRevision | None:
        with self._open(owner) as db:
            if db is None:
                return None
            row = db.execute('SELECT body FROM revisions WHERE id = ?', (revision_id,)).fetchone()
            return _revision.validate_json(row[0]) if row else None

    @staticmethod
    def _latest(db, revision_id: str, video_id: str) -> Registration | None:
        if not db or not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='registrations'"
        ).fetchone():
            return None
        row = db.execute(
            'SELECT body FROM registrations WHERE revision=? AND video=? ORDER BY rowid DESC LIMIT 1',
            (revision_id, video_id),
        ).fetchone()
        return _registration.validate_json(row[0]) if row else None

    def latest(self, owner: str, revision_id: str, video_id: str) -> Registration | None:
        with self._open(owner) as db:
            return self._latest(db, revision_id, video_id)

    def append_registration(self, owner: str, record: Registration, previous_id: str | None):
        with self._open(owner, write=True) as db:
            latest = self._latest(db, record.revision_id, record.video_id)
            if (latest.id if latest else None) != previous_id:
                raise HTTPException(409, 'This alignment changed. Open the view again.')
            db.execute('INSERT INTO registrations (id, revision, video, body) VALUES (?, ?, ?, ?)',
                       (record.id, record.revision_id, record.video_id, _registration.dump_json(record).decode()))

    def create(self, owner: str, name: str) -> DigitalTrack:
        track = DigitalTrack(secrets.token_hex(12), name)
        with self._open(owner, write=True) as db:
            db.execute('INSERT INTO tracks VALUES (?, ?)', (track.id, name))
        return track

    def add_layout(self, owner: str, track_id: str, name: str) -> DigitalTrack:
        with self._open(owner, write=True) as db:
            if not db.execute('SELECT 1 FROM tracks WHERE id = ?', (track_id,)).fetchone():
                raise HTTPException(404, 'Track not found.')
            db.execute('INSERT INTO layouts VALUES (?, ?, ?)', (secrets.token_hex(12), name, track_id))
            return self._tracks(db, track_id)[0]

    def snapshot(self, owner: str, video_id: str) -> MapSource:
        """Read under the recording lock. Keep nanosecond timestamps out of JS comparisons."""
        try:
            video, view = self.store.recording(owner, video_id)
            cal = self.store.calibration(owner, video_id)
            if not cal:
                raise HTTPException(422, 'Calibrate the track first.')
            stat = video.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
            digest = hashlib.sha256(cal.model_dump_json().encode()).hexdigest()
            interval = (view.first, view.last) if view else None
            asset = view.asset_id if view else video_id
            key = hashlib.sha256(repr((video_id, asset, interval, stamp, digest)).encode())
            folder = self.store.data_root / 'users' / owner / 'studio' / video_id
            for name in ('lens.json', 'floor.json'):
                path = folder / name
                if path.exists() and (name != 'floor.json' or cal.use_grid):
                    key.update(name.encode() + hashlib.sha256(path.read_bytes()).digest())
            return MapSource(video_id, key.hexdigest(), digest, stamp, cal.drive_mask, asset, interval)
        except (ValidationError, OSError) as exc:
            raise HTTPException(422, 'Check the recording and its calibration.') from exc

    def publish(self, owner: str, track_id: str, layout_id: str, mask: DriveMask, *,
                tile_size_m: float | None = None, video_id: str | None = None,
                source_key: str | None = None, base_revision_id: str | None = None) -> DigitalTrack:
        digest = stamp = observation = None
        if video_id:
            with self.store.lock:
                source = self.snapshot(owner, video_id)
            if source_key and source_key != source.source_key:
                raise HTTPException(409, 'The recording changed. Open the view again.')
            if not source.mask or not source.mask.outer:
                raise HTTPException(422, 'Set the track limits before publishing this recording.')
            if not source_key:
                mask = source.mask
            digest, stamp, source_key = source.calibration_digest, source.stamp, source.source_key
            if stamp[0]:
                try:
                    _, observation = recording_floor(self.store, owner, source)
                except HTTPException:
                    # A published outline remains useful without a readable frame.
                    observation = None
                with self.store.lock:
                    if self.snapshot(owner, video_id).source_key != source_key:
                        raise HTTPException(409, 'The recording changed. Open the view again.')
        if not mask.outer:
            raise HTTPException(422, 'A published layout needs an outline.')
        check_islands(mask)
        with self._open(owner, write=True) as db:
            if base_revision_id and not db.execute(
                'SELECT 1 FROM revisions WHERE id = ? AND layout = ?', (base_revision_id, layout_id)
            ).fetchone():
                raise HTTPException(404, 'Layout revision not found.')
            if not db.execute('SELECT 1 FROM layouts WHERE id = ? AND track = ?',
                              (layout_id, track_id)).fetchone():
                raise HTTPException(404, 'Layout not found.')
            number, = db.execute('SELECT COALESCE(MAX(number), 0) + 1 FROM revisions WHERE layout = ?',
                                 (layout_id,)).fetchone()
            revision = TrackRevision(
                secrets.token_hex(12), number, tuple(mask.outer), tuple(map(tuple, mask.holes)),
                tile_size_m, video_id, digest, stamp, source_key, base_revision_id,
            )
            db.execute('INSERT INTO revisions VALUES (?, ?, ?, ?)',
                       (revision.id, layout_id, number, _revision.dump_json(revision).decode()))
            if observation:
                db.execute('INSERT INTO floor_references VALUES (?, ?)',
                           (revision.id, json.dumps(observation)))
            return self._tracks(db, track_id)[0]
