"""Coordinate explicit calibration edits and optional limit detection per Run source."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass

from ...core.bird import file_key
from ..schemas import Calibration
from .recording_store import Recording, RecordingStore, SetupChanged


@dataclass(frozen=True)
class SavedCalibration:
    calibration: Calibration
    version: str


@dataclass
class _Detection:
    version: str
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
    def __init__(self, store: RecordingStore, project_limits):
        self.store = store
        self.project_limits = project_limits
        self.pending: dict[Recording, _Detection] = {}

    def save(self, recording: Recording, body: Calibration, version: str | None,
             *, auto_limits: bool) -> SavedCalibration:
        with self.store.lock:
            current = recording.verify_setup(version)
            limits = _limits_for_save(recording.calibration(), body, auto_limits)
            if limits is not None:
                return self._write(recording, body, *limits)
            check = self.pending[recording] = _Detection(current, file_key(recording.path))
        return self._detect(recording, body, check)

    def backfill(self, recording: Recording, body: Calibration, version: str | None):
        with self.store.lock:
            try:
                current = recording.verify_setup(version)
            except SetupChanged:
                if not version:
                    raise
                return None
            # The request identifies a saved snapshot. Never apply client edits here.
            saved = recording.calibration()
            if saved is None or saved != body or saved.limits_checked or saved.drive_mask:
                return None
            media = file_key(recording.path)
            pending = self.pending.get(recording)
            if pending:
                if pending.version == current and pending.media == media:
                    return pending.followers
                return None
            check = self.pending[recording] = _Detection(current, media, Future())
        return self._detect(recording, saved, check)

    def _write(self, recording, body, mask, checked):
        updated = body.model_copy(update={'drive_mask': mask, 'limits_checked': checked})
        recording.verify_current()
        self.store.atomic_json(recording.artifact('calibration.json'), updated.model_dump())
        self.pending.pop(recording, None)
        return SavedCalibration(updated, recording.setup_version())

    def _detect(self, recording, body, check):
        # Run outside the lock. Only the worker settles the shared result, even
        # if the original HTTP request disconnects while detection is running.
        followers = check.followers
        try:
            mask = self.project_limits(recording.path, recording.folder, body)
            with self.store.lock:
                current = (self.pending.get(recording) is check
                           and recording.setup_version() == check.version
                           and recording.path.is_file() and file_key(recording.path) == check.media)
                if not current and followers is None:
                    raise SetupChanged()
                result = self._write(recording, body, mask, True) if current else None
        except BaseException as exc:
            if followers is not None:
                followers.set_exception(exc)
            raise
        else:
            if followers is not None:
                followers.set_result(result)
            return result
        finally:
            with self.store.lock:
                if self.pending.get(recording) is check:
                    del self.pending[recording]
