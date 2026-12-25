"""One ordered stream of immutable measurement batches per camera connection."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
from pathlib import Path
import sqlite3

from ...analysis.metrics import MOTION, car_summary
from ...core.reid import PHOTO_DESCRIPTOR_VERSION
from . import practice_archive
from .activity_catalogue import CatalogueUnavailable
from .live_measures import LiveMeasures


def save_summary(db, stint, motion=None, peak_g=None):
    """Store the record of a Stint from its saved laps and the motion measured since the last record."""
    stored, = db.execute('SELECT summary FROM stints WHERE id=?', (stint,)).fetchone()
    known = {key: value for key, value in json.loads(stored or '{}').items() if key in MOTION}
    known.update(motion or {})
    if peak_g is not None:
        known['peak_g'] = max(peak_g, known.get('peak_g') or 0.)
    laps = db.execute('SELECT duration, sectors FROM passages WHERE stint=? ORDER BY number', (stint,)).fetchall()
    splits = [json.loads(sectors) for _, sectors in laps if sectors]
    record = car_summary([duration for duration, _ in laps], known, sum(map(min, zip(*splits))) if splits else None)
    db.execute('UPDATE stints SET summary=? WHERE id=?', (json.dumps(record), stint))


@dataclass(frozen=True, slots=True)
class Measurements:
    samples: tuple
    lap: tuple | None = None                # stint, number, at, duration
    motion: tuple[tuple[str, dict], ...] = ()   # Motion.summary of the Stints to measure
    leaving: tuple[str, ...] = ()
    reason: str | None = None
    photos: tuple[tuple[str, bytes, float | None, str | None], ...] = ()
    measures: LiveMeasures = field(default_factory=LiveMeasures)

    def apply(self, db):
        if self.samples:
            db.executemany('INSERT INTO positions VALUES(?,?,?,?,?,?)', self.samples)
            latest = {row[0]: row[1] for row in self.samples}
            db.executemany('UPDATE stints SET seen=? WHERE id=?', [(t, k) for k, t in latest.items()])
        rejected = set()
        if self.photos:
            rejected = practice_archive.rejected(db, [photo[0] for photo in self.photos])
            accepted = [photo for photo in self.photos if photo[0] not in rejected]
            db.executemany("""INSERT INTO photos VALUES(?,?,?,?,?) ON CONFLICT(stint) DO UPDATE SET
                at=excluded.at, camera=excluded.camera, descriptor=excluded.descriptor, jpeg=excluded.jpeg
                WHERE photos.jpeg IS NOT NULL""",
                           ((stint, at, camera, PHOTO_DESCRIPTOR_VERSION, jpeg) for stint, jpeg, at, camera in accepted))
        summaries = dict(self.motion)
        peaks = {}
        if self.lap:
            db.execute('INSERT INTO passages(stint, number, at, duration) VALUES(?,?,?,?)', self.lap)
            stint, number, at, duration = self.lap
            summaries.setdefault(stint)
            peaks[stint] = self.measures.peak_g(db, stint, at, at - duration, lap=number)
        for stint in self.leaving:
            seen, = db.execute('SELECT seen FROM stints WHERE id=?', (stint,)).fetchone()
            peaks[stint] = self.measures.peak_g(db, stint, seen)
        for stint, motion in summaries.items():
            save_summary(db, stint, motion, peaks.get(stint))
        db.executemany('UPDATE stints SET reason=? WHERE id=? AND reason IS NULL',
                       [(self.reason, key) for key in self.leaving])
        return bool(rejected)


class PracticeWriter:
    """Single producer. Only the worker opens, uses and closes its SQLite connection."""

    capacity = 2

    def __init__(self, path: Path, *, photo_limit_reached=None, on_commit=None):
        self.path = path
        self._photo_limit_reached = photo_limit_reached
        self._on_commit = on_commit
        self._db = None
        self._failed = False
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='practice')
        self._pending = deque()

    def _write(self, batch):
        if self._failed:
            raise CatalogueUnavailable('A previous practice transaction failed.')
        try:
            if self._db is None:
                if self.path.is_symlink() or not self.path.is_file():
                    raise CatalogueUnavailable('Invalid practice catalogue.')
                self._db = sqlite3.connect(self.path, timeout=3)
                self._db.execute('PRAGMA foreign_keys=ON')
                self._db.execute('PRAGMA synchronous=FULL')
            with self._db:
                self._db.execute('BEGIN IMMEDIATE')
                limited = batch.apply(self._db)
            if limited and self._photo_limit_reached is not None:
                self._photo_limit_reached.set()
        except Exception as exc:
            # No later batch may publish a lap across missing evidence.
            self._failed = True
            raise CatalogueUnavailable('Could not save practice measurements.') from exc
        if self._on_commit:
            self._on_commit(batch)

    def check(self, *, wait=False):
        while self._pending and (wait or self._pending[0].done()):
            self._pending[0].result()
            self._pending.popleft()

    def submit(self, batch: Measurements, *, wait: bool):
        self.check()
        if len(self._pending) == self.capacity:
            self._pending[0].result()
            self._pending.popleft()
        self._pending.append(self._pool.submit(self._write, batch))
        if wait:
            self.check(wait=True)

    def _disconnect(self):
        if self._db is not None:
            self._db.close()
            self._db = None

    def close(self):
        try:
            self.check(wait=True)
        finally:
            with self._pool:
                self._pool.submit(self._disconnect).result()
