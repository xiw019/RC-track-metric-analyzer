"""An owner scoped catalogue of venues, layouts and immutable metric outlines."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
from contextlib import closing, contextmanager

from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

from ...core.drivable import DriveMask
from ...domain.track_library import DigitalTrack, TrackLayout, TrackRevision
from .recording_store import RecordingStore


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
"""
_revision = TypeAdapter(TrackRevision)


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

    def revision(self, owner: str, revision_id: str) -> TrackRevision | None:
        with self._open(owner) as db:
            if db is None:
                return None
            row = db.execute('SELECT body FROM revisions WHERE id = ?', (revision_id,)).fetchone()
            return _revision.validate_json(row[0]) if row else None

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

    def publish(self, owner: str, track_id: str, layout_id: str, mask: DriveMask, *,
                tile_size_m: float | None = None, video_id: str | None = None) -> DigitalTrack:
        digest = stamp = None
        if video_id:
            # Release the recording lock before opening a catalogue transaction.
            try:
                with self.store.lock:
                    video = self.store.video(owner, video_id)
                    cal = self.store.calibration(owner, video_id)
                    stat = video.stat()
            except (ValidationError, OSError) as exc:
                raise HTTPException(422, 'Check the recording and its calibration.') from exc
            if not cal or not cal.drive_mask or not cal.drive_mask.outer:
                raise HTTPException(422, 'Set the track limits before publishing this recording.')
            mask = cal.drive_mask
            digest = hashlib.sha256(cal.model_dump_json().encode()).hexdigest()
            stamp = (stat.st_size, stat.st_mtime_ns)
        if not mask.outer:
            raise HTTPException(422, 'A published layout needs an outline.')
        with self._open(owner, write=True) as db:
            if not db.execute('SELECT 1 FROM layouts WHERE id = ? AND track = ?',
                              (layout_id, track_id)).fetchone():
                raise HTTPException(404, 'Layout not found.')
            number, = db.execute('SELECT COALESCE(MAX(number), 0) + 1 FROM revisions WHERE layout = ?',
                                 (layout_id,)).fetchone()
            revision = TrackRevision(
                secrets.token_hex(12), number, tuple(mask.outer), tuple(map(tuple, mask.holes)),
                tile_size_m, video_id, digest, stamp,
            )
            db.execute('INSERT INTO revisions VALUES (?, ?, ?, ?)',
                       (revision.id, layout_id, number, _revision.dump_json(revision).decode()))
            return self._tracks(db, track_id)[0]
