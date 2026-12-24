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

from ...core.bird import GroundMotion, atomic_bytes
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


def projection_key(source: ReportSource, raw, cal) -> str:
    # Car names and observations can change without changing camera geometry.
    inputs = [1, source.owner, asdict(source.source), tracked_range(raw), raw['video'], cal.model_dump(mode='json')]
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode())
    for name in ('lens.json', 'floor.json') if cal.use_grid else ('lens.json',):
        path = source.folder / name
        if path.is_file():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def save_projection(source, raw, cal, key, motion: GroundMotion) -> bytes | None:
    try:
        if key != projection_key(source, raw, cal):
            return None
        data = BytesIO()
        np.savez(data, key=key, matrix=motion.matrix, lens=json.dumps(motion.lens),
                 transforms=motion.transforms, ok=motion.ok)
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
            if saved['key'].item() != projection_key(source, raw, cal):
                raise ValueError('Stale report geometry')
            matrix, transforms, ok = saved['matrix'], saved['transforms'], saved['ok']
            lens = json.loads(saved['lens'].item())
        if (ok.ndim != 1 or ok.dtype != bool or len(ok) <= tracked_range(raw)[1] or not ok.any()
                or transforms.shape != (len(ok), 3, 3) or matrix.shape != (3, 3)
                or not np.isfinite(matrix).all() or not np.isfinite(transforms).all()
                or np.linalg.matrix_rank(matrix) != 3):
            raise ValueError('Invalid report geometry')
        return GroundMotion(matrix, lens, transforms, ok, cal)
    except (OSError, EOFError, BadZipFile, KeyError, ValueError, TypeError, IndexError, cv2.error) as exc:
        raise HTTPException(409, _RECONNECT) from exc
