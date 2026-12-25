from __future__ import annotations

import hashlib
from contextlib import nullcontext
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

from fastapi import HTTPException

from ..schemas import (
    Calibration,
    TimingLine,
)
from . import media
from .activity_catalogue import ActivityCatalogue, CatalogueUnavailable, RecordingView, RunRecording

VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
_VIDEO_ID = re.compile(r'[0-9a-f]{24}')


class SetupChanged(HTTPException):
    def __init__(self):
        super().__init__(409, 'Calibration changed. Reopen this Run before editing.',
                         headers={'X-RC-Conflict': 'setup'})


class TracksChanged(HTTPException):
    def __init__(self):
        super().__init__(409, 'The saved tracks changed. Reopen this Run before editing.',
                         headers={'X-RC-Conflict': 'tracks'})


def _invalid_number(value):
    raise ValueError(f'Non-finite number in saved tracks: {value}')


@dataclass(frozen=True, slots=True)
class ReportVersions:
    tracks: str
    setup: str


@dataclass(frozen=True, slots=True)
class Setup:
    """The editable inputs of one source at one revision. A source without a row is at revision 0."""

    revision: int = 0
    calibration: Calibration | None = None
    timing: TimingLine | None = None
    lens: dict | None = None

    @property
    def version(self) -> str:
        return str(self.revision)

    @property
    def line(self) -> Calibration | TimingLine | None:
        """A calibration owns the finish line. The camera-view line times uncalibrated sources."""
        return self.calibration or self.timing


def read_setup(db, source: str) -> Setup:
    row = db.execute('SELECT revision, calibration, timing, lens FROM setup WHERE source=?',
                     (source,)).fetchone() if db is not None else None
    if not row:
        return Setup()
    try:
        return Setup(row[0], Calibration.model_validate_json(row[1]) if row[1] else None,
                     TimingLine.model_validate_json(row[2]) if row[2] else None,
                     json.loads(row[3]) if row[3] else None)
    except ValueError as exc:
        raise HTTPException(409, 'The saved report does not match this Run source.') from exc


@dataclass(frozen=True, slots=True)
class Analysis:
    """One committed tracking publication. Its samples file never changes."""

    id: str
    fps: float
    laps_setup: int | None
    edits: int
    # Lap length in metres that the stored sectors divide, when laps align by distance.
    length: float | None = None
    # JSON of the finish line the system chose for these laps. None when the driver placed the line.
    finish: str | None = None

    @property
    def version(self) -> str:
        """Editors and exports include display names. Timing and assignments pin only the id."""
        return f'{self.id}:{self.edits}' if self.edits else self.id


def current_analysis(db, source: str) -> Analysis | None:
    row = db.execute('SELECT id, fps, laps_setup, edits, length, finish FROM analysis WHERE source=?',
                     (source,)).fetchone() if db is not None else None
    return Analysis(*row) if row else None


def tracks_version(analysis: Analysis | None) -> str:
    return analysis.version if analysis else 'none'


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Setup and analysis of a visible source, read in one transaction."""

    setup: Setup
    analysis: Analysis | None

    @property
    def versions(self) -> ReportVersions:
        return ReportVersions(tracks_version(self.analysis), self.setup.version)

    @property
    def published(self) -> bool:
        return self.analysis is not None and self.analysis.laps_setup == self.setup.revision


@dataclass(frozen=True, slots=True)
class ReportSource:
    """Saved evidence belongs to a Run source even while its media is offline."""

    owner_root: Path
    video_id: str
    source: RunRecording

    @property
    def owner(self) -> str:
        return self.owner_root.name

    @property
    def view(self) -> RecordingView:
        return self.source.view

    @property
    def folder(self) -> Path:
        return self.owner_root / 'studio' / self.video_id

    @property
    def catalogue(self) -> ActivityCatalogue:
        return ActivityCatalogue(self.owner_root)

    def tracks_file(self, analysis: str) -> Path:
        return self.folder / f'tracks-{analysis}.json'

    def snapshot(self, expected_setup: str | None = None, expected_tracks: str | None = None, *, db=None) -> Snapshot:
        """Reject a moved or hidden source and a stale editor before any slow work."""
        with nullcontext(db) if db is not None else self.catalogue.transaction() as db:
            if self.source != ActivityCatalogue.bound_recording(db, self.video_id):
                raise HTTPException(404, 'Recording not found.')
            current = Snapshot(read_setup(db, self.video_id), current_analysis(db, self.video_id))
        if expected_setup is not None and expected_setup != current.setup.version:
            raise SetupChanged()
        if expected_tracks is not None and expected_tracks != current.versions.tracks:
            raise TracksChanged()
        return current

    def setup(self) -> Setup:
        with self.catalogue.transaction() as db:
            return read_setup(db, self.video_id)

    def verify_setup(self, expected: str | None) -> Setup:
        setup = self.setup()
        if expected != setup.version:
            raise SetupChanged()
        return setup

    def save_setup(self, expected: str | None, **changes) -> Setup:
        """Replace whole documents at the revision the editor saw. Exactly one concurrent writer wins."""
        with self.catalogue.transaction(write=True) as db:
            current = self.snapshot(db=db).setup
            if expected != current.version:
                raise SetupChanged()
            saved = replace(current, revision=current.revision + 1, **changes)
            db.execute('INSERT OR REPLACE INTO setup VALUES(?,?,?,?,?)', (
                self.video_id, saved.revision,
                saved.calibration and saved.calibration.model_dump_json(),
                saved.timing and saved.timing.model_dump_json(),
                None if saved.lens is None else json.dumps(saved.lens, allow_nan=False)))
        return saved

    def analysis(self) -> Analysis | None:
        with self.catalogue.transaction() as db:
            return current_analysis(db, self.video_id)

    def tracks_version(self) -> str:
        return tracks_version(self.analysis())

    def read_tracks(self, *, expected: str | None = None, original_names=False) -> dict:
        """Read the committed generation and check that it belongs to this link."""
        with self.catalogue.transaction() as db:
            analysis = current_analysis(db, self.video_id)
            if expected is not None and expected != tracks_version(analysis):
                raise TracksChanged()
            if analysis is None:
                raise HTTPException(404, 'No tracking results yet.')
            names = {} if original_names else dict(db.execute(
                'SELECT track, alias FROM analysis_track WHERE analysis=? AND alias IS NOT NULL', (analysis.id,)))
        path = self.tracks_file(analysis.id)
        try:
            tracks = None if path.is_symlink() else json.loads(path.read_bytes(), parse_constant=_invalid_number)
        except (OSError, ValueError) as exc:
            raise HTTPException(409, 'The saved report does not match this Run source.') from exc
        if not self.owns_tracks(tracks):
            raise HTTPException(409, 'The saved report does not match this Run source.')
        for car in tracks['cars']:
            if car['id'] in names:
                car['name'] = names[car['id']]
        return tracks

    def owns_tracks(self, tracks: dict) -> bool:
        view = self.view
        try:
            if tracks['video']['id'] != view.id:
                return False
            # Each saved observation must map to one unambiguous assignment and lap key.
            ids = [car['id'] for car in tracks['cars']]
            if len(set(ids)) != len(ids) or any(type(i) is not int or not 1 <= i < 2**63 for i in ids):
                return False
            first, last = media.tracked_range(tracks)
            return (type(first) is int and type(last) is int and view.first <= first <= last <= view.last
                    and all(type(row['frame']) is int and first <= row['frame'] <= last
                            for car in tracks['cars'] for row in car['samples']))
        except (KeyError, IndexError, TypeError):
            return False

    def verify_current(self) -> None:
        if self.catalogue.recording(self.video_id) != self.source:
            raise HTTPException(404, 'Recording not found.')


@dataclass(frozen=True, slots=True)
class Recording(ReportSource):
    """Playback and editing additionally require the original media."""

    path: Path

    def artifact(self, name: str) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        return self.folder / name

    def _matches_media(self) -> bool:
        try:
            if self.path.parent.is_symlink() or self.path.is_symlink() or not self.path.is_file():
                return False
            # Windows can still stat the original spelling after a case-only rename.
            if os.name == 'nt' and self.path.resolve(strict=True).name != self.path.name:
                return False
        except (OSError, RuntimeError):
            return False
        return self.view.available(self.path)

    def verify_current(self) -> None:
        """Recheck the binding after a slow operation without another directory scan."""
        if not self._matches_media():
            raise HTTPException(404, 'Recording not found.')
        ReportSource.verify_current(self)

    def save_setup(self, expected: str | None, **changes) -> Setup:
        if not self._matches_media():
            raise HTTPException(404, 'Recording not found.')
        return ReportSource.save_setup(self, expected, **changes)

    def analysis_source(self, *, default_end=False):
        """Intersect a saved view with visible frames without changing the original link."""
        path, view = self.path, self.view
        try:
            meta = media.video_metadata(path)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        self.verify_current()
        if view.last >= meta['frames']:
            # A saved short result can still be reviewed. A new job must not silently
            # shorten an explicitly pinned end when the caller omits its own range.
            if view.first >= meta['frames'] - 1:
                raise HTTPException(422, 'Choose at least two frames inside this recording.')
            if default_end and self.source.link.end_frame is not None:
                raise HTTPException(422, 'Choose an end frame inside the recording.')
            view = replace(view, last=meta['frames'] - 1)
        return path, view, meta


def _discard_uncommitted(data_root: Path) -> None:
    """A samples file without an analysis row belongs to a publication that never committed."""
    users = data_root / 'users'
    if users.is_symlink() or not users.is_dir():
        return
    for home in users.iterdir():
        files = [] if home.is_symlink() else [
            path for path in home.glob('studio/*/tracks-*.json')
            if not path.is_symlink() and not path.parent.is_symlink() and not path.parents[1].is_symlink()]
        if not files:
            continue
        try:
            with ActivityCatalogue(home).transaction() as db:
                known = {row[0] for row in db.execute('SELECT id FROM analysis')} if db is not None else set()
            for path in files:
                if path.stem.removeprefix('tracks-') not in known:
                    path.unlink(missing_ok=True)
        except (CatalogueUnavailable, OSError):
            # Unreferenced files are never read. The next start retries.
            logging.getLogger(__name__).warning('Could not discard unpublished tracks in %s', home, exc_info=True)


class RecordingStore:
    """Paths and locks shared by the routes and the single tracking worker."""

    def __init__(self, data_root: Path):
        self.data_root = data_root
        self.lock = threading.Lock()
        self.projection_lock = threading.Lock()
        _discard_uncommitted(data_root)

    def videos_dir(self, username, *, create=True):
        path = self.data_root / 'users' / username / 'videos'
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def asset_id(name: str) -> str:
        # This key also addresses media imported by earlier desktop builds.
        return hashlib.sha256(name.encode()).hexdigest()[:24]

    def listing(self, username: str, *, names: set[str] | None = None) -> dict[str, Path]:
        """Only explicit library discovery creates a missing media directory."""
        if names is None:
            return self._scan(self.videos_dir(username))
        if not names:
            return {}
        folder = self.videos_dir(username, create=False)
        try:
            return {} if folder.is_symlink() else self._scan(folder, names)
        except OSError:
            # An offline media folder must not prevent reading the Run journal.
            return {}

    def _scan(self, folder: Path, names: set[str] | None = None) -> dict[str, Path]:
        # Match actual directory entries exactly, even on case-insensitive disks.
        files = {}
        with os.scandir(folder) as entries:
            for entry in entries:
                if names is not None and entry.name not in names:
                    continue
                path = Path(entry.path)
                if path.suffix.lower() not in VIDEO_EXTENSIONS or not entry.is_file(follow_symlinks=False):
                    continue
                files[self.asset_id(entry.name)] = path
                if names is not None and len(files) == len(names):
                    break
        return files

    def report_source(self, username: str, session_id: str, run_id: str, link_id: str) -> ReportSource:
        owner_root = self.data_root / 'users' / username
        if not _VIDEO_ID.fullmatch(link_id):
            raise HTTPException(404, 'Recording not found.')
        source = ActivityCatalogue(owner_root).recording(link_id)
        if source is None or (source.session_id, source.run_id) != (session_id, run_id):
            raise HTTPException(404, 'Recording not found.')
        return self.bound_report(owner_root, source)

    @staticmethod
    def bound_report(owner_root: Path, source: RunRecording, *, studio=None) -> ReportSource:
        """Use the verified link in the caller's catalogue snapshot, even with offline media."""
        link_id = source.link.id
        if not _VIDEO_ID.fullmatch(link_id):
            raise HTTPException(404, 'Recording not found.')
        report = ReportSource(owner_root, link_id, source)
        folder = report.folder
        studio = studio or owner_root.resolve() / 'studio'
        if folder.resolve() != studio / link_id or (folder / 'report-motion.npz').is_symlink():
            raise HTTPException(404, 'Recording not found.')
        return report

    def _resolve(self, username: str, video_id: str) -> Recording | None:
        # The ID also names the work directory. Reject malformed saved links.
        if not isinstance(video_id, str) or not _VIDEO_ID.fullmatch(video_id):
            return None
        owner_root = self.data_root / 'users' / username
        source = ActivityCatalogue(owner_root).recording(video_id)
        if source is None:
            return None
        view = source.view
        files = self.listing(username, names={view.name})
        path = files.get(view.asset_id)
        if path is None or not view.available(path):
            return None
        return Recording(owner_root, video_id, source, path)

    def recording(self, username: str, video_id: str) -> Recording:
        recording = self._resolve(username, video_id)
        if recording is None:
            raise HTTPException(404, 'Recording not found.')
        return recording

    def artifact(self, username, video_id, name):
        return self.recording(username, video_id).artifact(name)

    @staticmethod
    def atomic_json(path, value):
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
        # Windows readers outside Studio's publication lock can briefly
        # prevent replacement. Retry only the commit of the same staged bytes.
        for delay in (0.001, 0.004, 0.016):
            try:
                temp.replace(path)
                return
            except PermissionError as exc:
                if getattr(exc, 'winerror', None) not in (5, 32):
                    raise
                time.sleep(delay)
        temp.replace(path)
