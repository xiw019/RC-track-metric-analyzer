"""Save a calibration with its track limits. A new floor projection finds them again."""

import cv2
import numpy as np
from fastapi import HTTPException

from ...core.bird import FloorProjection
from ...core.track_limits import detect_limits
from ..measurements import matrix_for
from ..schemas import Calibration
from . import media
from .recording_store import Recording


def suggest_limits(plane):
    """Limits are optional. A floor that cannot be read leaves the map without them."""
    try:
        return detect_limits(media.read_frame(plane.video, plane.reference), plane)
    except (ValueError, OSError, HTTPException, cv2.error, np.linalg.LinAlgError):
        return None


def with_limits(recording: Recording, cal: Calibration, lens) -> Calibration:
    try:
        mask = suggest_limits(FloorProjection(recording.path, recording.folder, cal, matrix_for(cal), lens=lens))
    except (ValueError, OSError, cv2.error, np.linalg.LinAlgError):
        mask = None
    return cal.model_copy(update={'drive_mask': mask})


def _projection(cal: Calibration):
    return cal.points, cal.width, cal.height, cal.reference, cal.tile_points


def edited(recording: Recording, body: Calibration, version: str | None, *, auto_limits: bool) -> Calibration:
    """The calibration to store. A driver's outline or its removal stays until the projection moves."""
    setup = recording.verify_setup(version)
    old = setup.calibration
    same = old is not None and _projection(old) == _projection(body)
    if body.drive_mask and (same or not old or body.drive_mask != old.drive_mask):
        return body
    if body.drive_mask is None and not auto_limits:
        return body
    if same:
        return body.model_copy(update={'drive_mask': old.drive_mask})
    return with_limits(recording, body, setup.lens)
