"""Keep the geometry of a measured Run separate from the replaceable preview cache."""

from dataclasses import asdict
import hashlib
from io import BytesIO
import json
import logging
from pathlib import Path
from typing import NamedTuple
from zipfile import BadZipFile

import cv2
from fastapi import HTTPException
import numpy as np

from ...core.bird import GroundMotion, atomic_bytes, extra_finish_frame
from .media import tracked_range
from .recording_store import ReportSource


MOTION_FILE = 'report-motion.npz'
_RECONNECT = 'Reconnect the original video and open its report to prepare offline analysis.'


def file_digest(path: Path) -> bytes | None:
    try:
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').digest()
    except FileNotFoundError:
        return None


class ProjectionFiles(NamedTuple):
    motion: bytes | None
    alignment: bytes | None
    modified: int | None


def alignment_stamp(folder: Path):
    # The preview URL incorporates the timestamp even if the alignment is unchanged.
    path = folder / 'alignment.npz'
    digest = file_digest(path)
    return digest, path.stat().st_mtime_ns if digest else None


class ProjectionKey(NamedTuple):
    geometry: str
    reference: int
    extra: int | None

    def archive_key(self, frame: int) -> str:
        # The frame marker and its registration belong to the same archive.
        return hashlib.sha256(f'{self.geometry}:{frame}'.encode()).hexdigest()


def projection_key(source: ReportSource, raw, cal) -> ProjectionKey:
    # The camera fit survives edits to a finish line or a driving boundary.
    geometry = cal.model_dump(mode='json', exclude={
        'finish', 'finish_reference', 'drive_mask', 'limits_checked',
    })
    interval = tracked_range(raw)
    inputs = [2, source.owner, asdict(source.source), interval, raw['video'], geometry]
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode())
    lens = file_digest(source.folder / 'lens.json')
    if lens is not None:
        digest.update(b'lens' + lens)

    reference = cal.reference
    grid_path = source.folder / 'floor.json'
    if cal.use_grid and grid_path.is_file():
        data = grid_path.read_bytes()
        digest.update(b'grid' + data)
        # Match FloorProjection against the catalogue stamp without opening the media.
        grid = json.loads(data)
        if grid and grid['file'] == [source.view.size, source.view.modified]:
            reference = 0
    extra = extra_finish_frame(reference, interval, cal.finish_reference if cal.finish else None)
    return ProjectionKey(digest.hexdigest(), reference, extra)


def save_projection(source, raw, cal, key, motion: GroundMotion) -> bytes | None:
    try:
        if key != projection_key(source, raw, cal):
            return None
        data = BytesIO()
        extra = -1 if key.extra is None else key.extra
        np.savez(data, key=key.archive_key(extra), extra=extra,
                 matrix=motion.matrix, lens=json.dumps(motion.lens), transforms=motion.transforms, ok=motion.ok)
        path = source.folder / MOTION_FILE
        if not path.is_file() or path.read_bytes() != data.getvalue():
            atomic_bytes(path, data.getvalue())
        return hashlib.sha256(data.getvalue()).digest()
    except OSError:
        # A storage failure must not discard the measurements already made online.
        logging.getLogger(__name__).warning('Could not save report geometry for %s', source.video_id, exc_info=True)
        return None


def load_projection(source, raw, cal) -> GroundMotion:
    try:
        # Release the file before parsing. A damaged ZIP can fail before NumPy
        # creates its context manager, leaving Windows unable to replace it.
        with np.load(BytesIO((source.folder / MOTION_FILE).read_bytes()), allow_pickle=False) as saved:
            key = projection_key(source, raw, cal)
            extra = saved['extra'].item()
            if saved['key'].item() != key.archive_key(extra) or (key.extra is not None and extra != key.extra):
                raise ValueError('Stale report geometry')
            matrix, transforms, ok = saved['matrix'], saved['transforms'], saved['ok']
            lens = json.loads(saved['lens'].item())
        interval = tracked_range(raw)
        if (ok.ndim != 1 or ok.dtype != bool or len(ok) <= interval[1] or not ok[key.reference]
                or transforms.shape != (len(ok), 3, 3) or matrix.shape != (3, 3)
                or not np.isfinite(matrix).all() or not np.isfinite(transforms).all()
                or np.linalg.matrix_rank(matrix) != 3):
            raise ValueError('Invalid report geometry')
        if (type(extra) is not int or not -1 <= extra < len(ok)
                or extra >= 0 and extra_finish_frame(key.reference, interval, extra) is None):
            raise ValueError('Invalid finish frame')
        if extra >= 0 and key.extra is None:
            # align_frames registers the separate finish last. Discard only that
            # registration so the fixed-camera test sees the same mask as a fresh fit.
            ok[extra] = False
            transforms[extra] = np.eye(3)
        return GroundMotion(matrix, lens, transforms, ok, cal)
    except (OSError, EOFError, BadZipFile, KeyError, ValueError, TypeError, IndexError, cv2.error) as exc:
        raise HTTPException(409, _RECONNECT) from exc
