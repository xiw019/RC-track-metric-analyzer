from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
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
from .track_publication import recover_publications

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
class ReportSource:
    """Saved evidence belongs to a Run source even while its media is offline."""

    owner_root: Path
    video_id: str
    source: RunRecording | None

    @property
    def owner(self) -> str:
        return self.owner_root.name

    @property
    def view(self) -> RecordingView | None:
        return self.source.view if self.source else None

    @property
    def folder(self) -> Path:
        return self.owner_root / 'studio' / self.video_id

    @property
    def tracks_path(self) -> Path:
        return self.folder / 'tracks.json'

    def _version(self, stamp, digest) -> str:
        # Atomic replacements can preserve the content. In-place edits can preserve the stamp.
        digest.update(f'{self.video_id}:{stamp.st_ino}:{stamp.st_mtime_ns}'.encode())
        return digest.hexdigest()

    def artifact_version(self, name: str) -> str:
        try:
            with (self.folder / name).open('rb') as stream:
                return self._version(os.fstat(stream.fileno()), hashlib.file_digest(stream, 'sha256'))
        except FileNotFoundError:
            return 'none'

    def names_path(self, analysis: str) -> Path:
        # Only a locally computed generation can select an alias file.
        path = self.folder / f'names-{analysis}.json'
        if path.is_symlink():
            raise HTTPException(409, 'Invalid recording names.')
        return path

    def _editor_version(self, analysis: str) -> str:
        if analysis == 'none':
            return analysis
        names = self.artifact_version(self.names_path(analysis).name)
        return analysis if names == 'none' else f'{analysis}:{names}'

    def tracks_version(self) -> str:
        """Editors and exports include aliases. Timing and assignments pin only the measurement."""
        return self._editor_version(self.artifact_version('tracks.json'))

    def setup_version(self) -> str:
        """Pin the editable inputs, independently of tracks and derived projections."""
        digest = hashlib.sha256(self.video_id.encode())
        for name in ('calibration.json', 'timing.json', 'lens.json', 'floor.json'):
            digest.update(self.artifact_version(name).encode())
        return digest.hexdigest()

    def verify_setup(self, expected: str | None) -> str:
        version = self.setup_version()
        if (self.source or expected is not None) and expected != version:
            raise SetupChanged()
        return version

    def report_versions(self, expected_setup: str | None = None) -> ReportVersions | None:
        if not self.source:
            return None
        # Reject a stale editor before reading a potentially long tracking file.
        setup = self.setup_version() if expected_setup is None else self.verify_setup(expected_setup)
        return ReportVersions(self.tracks_version(), setup)

    def verify_tracks(self, expected: str) -> None:
        if expected != self.tracks_version():
            raise TracksChanged()

    def read_tracks(self, *, guard=None, expected: str | None = None) -> dict:
        """Check the saved link before using a report, even for another clip of the same file."""
        try:
            # Windows cannot replace an open file. Release the publication
            # lock before parsing and checking a potentially long recording.
            with guard or nullcontext(), self.tracks_path.open('rb') as stream:
                stamp = os.fstat(stream.fileno())
                data = stream.read()
            analysis = self._version(stamp, hashlib.sha256(data))
            with guard or nullcontext():
                version = self._editor_version(analysis)
                if expected is not None and expected != version:
                    raise TracksChanged()
                names = json.loads(self.names_path(analysis).read_bytes()) if ':' in version else {}
            tracks = json.loads(data.decode('utf-8'), parse_constant=_invalid_number)
        except FileNotFoundError as exc:
            raise HTTPException(404, 'No tracking results yet.') from exc
        except ValueError as exc:
            raise HTTPException(409, 'The saved report does not match this Run source.') from exc
        if self.view and not self._owns_tracks(tracks):
            raise HTTPException(409, 'The saved report does not match this Run source.')
        if not isinstance(names, dict) or not all(isinstance(name, str) for name in names.values()):
            raise HTTPException(409, 'Invalid recording names.')
        if names:
            for car in tracks['cars']:
                if str(car['id']) in names:
                    car['name'] = names[str(car['id'])]
        return tracks

    def _owns_tracks(self, tracks: dict) -> bool:
        view = self.view
        try:
            if tracks['video']['id'] != view.id:
                return False
            first, last = media.tracked_range(tracks)
            return (type(first) is int and type(last) is int and view.first <= first <= last <= view.last
                    and all(type(row['frame']) is int and first <= row['frame'] <= last
                            for car in tracks['cars'] for row in car['samples']))
        except (KeyError, IndexError, TypeError):
            return False

    def calibration(self) -> Calibration | None:
        path = self.folder / 'calibration.json'
        return Calibration.model_validate_json(path.read_text()) if path.exists() else None

    def timing_line(self) -> TimingLine | None:
        path = self.folder / 'timing.json'
        return TimingLine.model_validate_json(path.read_text()) if path.exists() else None

    def report_setup(self) -> tuple[Calibration | None, TimingLine | None]:
        try:
            cal = self.calibration()
            return cal, None if cal else self.timing_line()
        except (OSError, ValueError) as exc:
            raise HTTPException(409, 'The saved report does not match this Run source.') from exc

    def verify_current(self) -> None:
        if self.source and ActivityCatalogue(self.owner_root).recording(self.video_id) != self.source:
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
        return self.view is None or self.view.available(self.path)

    def verify_current(self) -> None:
        """Recheck the binding after a slow operation without another directory scan."""
        if not self._matches_media():
            raise HTTPException(404, 'Recording not found.')
        ReportSource.verify_current(self)

    def analysis_source(self, *, default_end=False):
        """Intersect a saved view with visible frames without changing the original link."""
        path, view = self.path, self.view
        try:
            meta = media.video_metadata(path)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        self.verify_current()
        if view and view.last >= meta['frames']:
            # A saved short result can still be reviewed. A new job must not silently
            # shorten an explicitly pinned end when the caller omits its own range.
            if view.first >= meta['frames'] - 1:
                raise HTTPException(422, 'Choose at least two frames inside this recording.')
            if default_end and self.source and self.source.link.end_frame is not None:
                raise HTTPException(422, 'Choose an end frame inside the recording.')
            view = replace(view, last=meta['frames'] - 1)
        return path, view, meta


class RecordingStore:
    """Paths and locks shared by the routes and the single tracking worker."""

    def __init__(self, data_root: Path, *, require_run: bool = False):
        self.require_run = require_run
        self.data_root = data_root
        self.lock = threading.Lock()
        self.projection_lock = threading.Lock()
        recover_publications(data_root)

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
    def bound_report(owner_root: Path, source: RunRecording) -> ReportSource:
        """Use the verified link in the caller's catalogue snapshot, even with offline media."""
        link_id = source.link.id
        if not _VIDEO_ID.fullmatch(link_id):
            raise HTTPException(404, 'Recording not found.')
        report = ReportSource(owner_root, link_id, source)
        inputs = ('tracks.json', 'calibration.json', 'timing.json', 'lens.json', 'floor.json', 'report-motion.npz')
        if (report.folder.resolve() != owner_root.resolve() / 'studio' / link_id
                or any((report.folder / name).is_symlink() for name in inputs)):
            raise HTTPException(404, 'Recording not found.')
        return report

    def _resolve(self, username: str, video_id: str) -> Recording | None:
        # The ID also names the work directory. Reject malformed saved links.
        if not isinstance(video_id, str) or not _VIDEO_ID.fullmatch(video_id):
            return None
        owner_root = self.data_root / 'users' / username
        # Only the legacy library accepts an asset ID without a Run.
        files = None if self.require_run else self.listing(username)
        if files is not None and video_id in files:
            return Recording(owner_root, video_id, None, files[video_id])
        source = ActivityCatalogue(owner_root).recording(video_id)
        if source is None:
            return None
        view = source.view
        if files is None:
            files = self.listing(username, names={view.name})
        path = files.get(view.asset_id)
        if path is None or not view.available(path):
            return None
        return Recording(owner_root, video_id, source, path)

    def find_video(self, username, video_id) -> Path | None:
        """Playback is optional when opening a saved analysis."""
        try:
            recording = self._resolve(username, video_id)
            return recording.path if recording else None
        except CatalogueUnavailable:
            return None

    def recording(self, username: str, video_id: str) -> Recording:
        recording = self._resolve(username, video_id)
        if recording is None:
            raise HTTPException(404, 'Recording not found.')
        return recording

    def analysis_source(self, username, video_id, *, default_end=False):
        return self.recording(username, video_id).analysis_source(default_end=default_end)

    def video(self, username, video_id):
        return self.recording(username, video_id).path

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

    def calibration(self, username, video_id):
        return self.recording(username, video_id).calibration()
