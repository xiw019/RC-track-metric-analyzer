"""Publish a track and rotate its previous generation under the recording lock."""

from __future__ import annotations

import json
import logging
import shutil
import stat
from pathlib import Path


_PENDING = '.tracks.pending'
_LOG = logging.getLogger(__name__)


def _linked(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


class _Publication:
    def __init__(self, current: Path):
        self.current = current
        self.previous = current.with_name('previous.json')
        self.stage = current.with_name(_PENDING)
        self.candidate = self.stage / 'candidate'
        self.backup = self.stage / 'backup'
        self.original = self.stage / 'original'
        self.absent = self.stage / 'absent'

    def recover(self) -> None:
        """A remaining candidate means the current file was never replaced."""
        if not self.stage.exists():
            return
        files = (self.candidate, self.backup, self.original, self.absent)
        if _linked(self.stage) or any(
            p not in files or _linked(p) or not p.is_file() for p in self.stage.iterdir()
        ):
            raise OSError('Unexpected contents in the track publication directory.')
        if self.candidate.exists() and not self.backup.exists():
            # A rotated backup must be identical to the still published track.
            # Preserve any unrelated edit and leave the staging files for review.
            if (self.original.exists() or self.absent.exists()) and self.previous.exists():
                if self.previous.read_bytes() != self.current.read_bytes():
                    raise OSError('The track backup changed during recovery.')
            if self.original.exists():
                self.original.replace(self.previous)
            elif self.absent.exists() and self.previous.exists():
                self.previous.replace(self.backup)
        # Clear the commit indicator first so cleanup itself can be interrupted.
        for path in files:
            path.unlink(missing_ok=True)
        self.stage.rmdir()

    def publish(self, result: dict, prepare=None) -> None:
        self.recover()
        self.stage.mkdir()
        try:
            self.candidate.write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
            if prepare:
                prepare(self.candidate)
            if self.current.exists():
                data = self.current.read_bytes()
                json.loads(data)  # Preserve the existing check for unreadable tracks.
                self.backup.write_bytes(data)
                if self.previous.exists():
                    # Until backup moves, the visible previous file is intact.
                    shutil.copyfile(self.previous, self.original)
                else:
                    self.absent.touch()
                self.backup.replace(self.previous)
            # This rename is the commit point. Readers always see a whole track.
            self.candidate.replace(self.current)
        except Exception:
            self.recover()
            raise
        try:
            self.recover()
        except OSError:
            # A committed result stays successful even if cleanup must wait.
            _LOG.warning('Track publication cleanup deferred for %s', self.current, exc_info=True)


def publish_tracks(current: Path, result: dict, *, prepare=None) -> None:
    _Publication(current).publish(result, prepare)


def recover_publications(data_root: Path) -> None:
    """Finish interrupted rotations before the application starts accepting work."""
    users = data_root / 'users'
    if not users.is_dir() or _linked(users):
        return
    for stage in users.glob(f'*/studio/*/{_PENDING}'):
        try:
            if any(_linked(folder) for folder in stage.parents[:3]):
                continue
            _Publication(stage.parent / 'tracks.json').recover()
        except OSError:
            # Leave recovery evidence intact. The next publication must retry.
            _LOG.warning('Track recovery deferred for %s', stage, exc_info=True)
