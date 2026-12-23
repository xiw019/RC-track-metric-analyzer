from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import replace
from pathlib import Path

from fastapi import HTTPException

from ..schemas import (
    Calibration,
    TimingLine,
)
from . import media
from .activity_catalogue import ActivityCatalogue, CatalogueUnavailable, RecordingView
from .track_publication import recover_publications

VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}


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

    def _resolve(self, username: str, video_id: str) -> tuple[Path | None, RecordingView | None]:
        files = self.listing(username)
        if video_id in files:
            return files[video_id], None
        # Linked views share original media. Their own ID scopes all mutable files.
        view = ActivityCatalogue(self.data_root / 'users' / username).view(video_id)
        if view is None:
            return None, None
        path = files.get(view.asset_id)
        return (path, view) if view.available(path) else (None, None)

    def find_video(self, username, video_id) -> Path | None:
        """Playback is optional when opening a saved analysis."""
        try:
            return self._resolve(username, video_id)[0]
        except CatalogueUnavailable:
            return None

    def recording(self, username: str, video_id: str) -> tuple[Path, RecordingView | None]:
        path, view = self._resolve(username, video_id)
        if path is None or (self.require_run and view is None):
            raise HTTPException(404, 'Recording not found.')
        return path, view

    def analysis_source(self, username, video_id, *, default_end=False):
        """Intersect a saved view with visible frames without changing the original link."""
        path, view = self.recording(username, video_id)
        try:
            meta = media.video_metadata(path)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if view and view.last >= meta['frames']:
            # A saved short result can still be reviewed. A new job must not silently
            # shorten an explicitly pinned end when the caller omits its own range.
            if view.first >= meta['frames'] - 1:
                raise HTTPException(422, 'Choose at least two frames inside this recording.')
            if default_end and not ActivityCatalogue(self.data_root / 'users' / username).open_ended(view):
                raise HTTPException(422, 'Choose an end frame inside the recording.')
            view = replace(view, last=meta['frames'] - 1)
        return path, view, meta

    def video(self, username, video_id):
        return self.recording(username, video_id)[0]

    def artifact(self, username, video_id, name):
        self.video(username, video_id)
        path = self.data_root / 'users' / username / 'studio' / video_id
        path.mkdir(parents=True, exist_ok=True)
        return path / name

    @staticmethod
    def atomic_json(path, value):
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
        temp.replace(path)

    def calibration(self, username, video_id):
        path = self.artifact(username, video_id, 'calibration.json')
        return Calibration.model_validate_json(path.read_text()) if path.exists() else None

    def timing_line(self, username, video_id):
        path = self.artifact(username, video_id, 'timing.json')
        return TimingLine.model_validate_json(path.read_text()) if path.exists() else None
