"""Extract a compact descriptor in the recording's calibrated floor frame."""

from pathlib import Path

import cv2
import numpy as np
from fastapi import HTTPException

from ...core.track_features import fingerprint
from .overhead import overhead


def recording_floor(store, owner, source):
    bird = overhead(store, owner, source.video_id)
    origin, ppm = bird['maskOrigin'], bird['ppm']
    path = store.artifact(owner, source.video_id, 'bird-' + Path(bird['image']).name)
    try:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError
        features = fingerprint(image, ppm, origin)
    except (OSError, ValueError, cv2.error) as exc:
        raise HTTPException(422, 'Could not load the camera image.') from exc
    finish = (np.float64(bird['finish']) / ppm + origin).tolist() if bird['finish'] else []
    mask = source.mask
    return bird, dict(features=features, outer=mask.outer if mask else [],
                      holes=mask.holes if mask else [], finish=finish)
