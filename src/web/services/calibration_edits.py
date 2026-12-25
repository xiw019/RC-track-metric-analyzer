"""Coordinate explicit calibration edits and optional limit detection per Run source."""

from __future__ import annotations

from concurrent.futures import Future
import threading
from dataclasses import dataclass

from ...core.bird import file_key
from ..schemas import Calibration
from .recording_store import Recording, Setup, SetupChanged


@dataclass(frozen=True)
class SavedCalibration:
    calibration: Calibration
    version: str


@dataclass
class _Detection:
    setup: Setup
    media: list
    # Only background checks can be joined. An explicit save owns its response.
    followers: Future[SavedCalibration | None] | None = None


def _limits_for_save(old: Calibration | None, body: Calibration, auto_limits: bool):
    """Return the outline and checked flag, or None when detection is needed."""
    fields = ('points', 'width', 'height', 'reference', 'tile_points', 'use_grid')
    same = old is not None and all(getattr(old, field) == getattr(body, field) for field in fields)
    if not auto_limits or body.drive_mask:
        if old and not same and old.drive_mask and body.drive_mask == old.drive_mask:
            # An outline from another projection no longer fits.
            return None, False
        return body.drive_mask, body.limits_checked if auto_limits else True
    if same and (old.limits_checked or old.drive_mask):
        return old.drive_mask, True
    return None


class CalibrationEdits:
    def __init__(self, project_limits, save_setup):
        self.project_limits = project_limits
        self.save_setup = save_setup
        self.lock = threading.Lock()
        self.pending: dict[Recording, _Detection] = {}

    def save(self, recording: Recording, body: Calibration, version: str | None,
             *, auto_limits: bool) -> SavedCalibration:
        setup = recording.verify_setup(version)
        limits = _limits_for_save(setup.calibration, body, auto_limits)
        if limits is not None:
            return self._write(recording, setup, body, *limits)
        check = _Detection(setup, file_key(recording.path))
        with self.lock:
            self.pending[recording] = check
        return self._detect(recording, body, check)

    def backfill(self, recording: Recording, body: Calibration, version: str | None):
        try:
            setup = recording.verify_setup(version)
        except SetupChanged:
            if not version:
                raise
            return None
        # The request identifies a saved snapshot. Never apply client edits here.
        saved = setup.calibration
        if saved is None or saved != body or saved.limits_checked or saved.drive_mask:
            return None
        media = file_key(recording.path)
        with self.lock:
            pending = self.pending.get(recording)
            if pending:
                if pending.setup.revision == setup.revision and pending.media == media:
                    return pending.followers
                return None
            check = self.pending[recording] = _Detection(setup, media, Future())
        return self._detect(recording, saved, check)

    def _write(self, recording, setup, body, mask, checked):
        """Only the revision the edit started from can be replaced."""
        updated = body.model_copy(update={'drive_mask': mask, 'limits_checked': checked})
        saved = self.save_setup(recording, setup.version, calibration=updated)
        with self.lock:
            self.pending.pop(recording, None)
        return SavedCalibration(updated, saved.version)

    def _detect(self, recording, body, check):
        # Only the worker settles the shared result, even if the original HTTP
        # request disconnects while detection is running.
        followers = check.followers
        try:
            mask = self.project_limits(recording.path, recording.folder, body, check.setup.lens)
            with self.lock:
                current = self.pending.get(recording) is check
            result = None
            if current and recording.path.is_file() and file_key(recording.path) == check.media:
                try:
                    result = self._write(recording, check.setup, body, mask, True)
                except SetupChanged:
                    pass
            if result is None and followers is None:
                raise SetupChanged()
        except BaseException as exc:
            if followers is not None:
                followers.set_exception(exc)
            raise
        else:
            if followers is not None:
                followers.set_result(result)
            return result
        finally:
            with self.lock:
                if self.pending.get(recording) is check:
                    del self.pending[recording]
