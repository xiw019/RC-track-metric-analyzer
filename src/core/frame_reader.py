"""Sequential decoding for a selected range of source frames."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from threading import Event

import cv2
import numpy as np


def median_background(images: list[np.ndarray]) -> np.ndarray:
    """Compute the pixel median in strips to bound temporary memory at high resolutions."""
    if any(image.shape != images[0].shape for image in images):
        raise ValueError('Video dimensions changed during analysis.')
    background = np.empty_like(images[0])
    for top in range(0, len(background), 64):
        rows = slice(top, top + 64)
        # Keep all observations of each pixel contiguous. Only the temporary
        # stack is reordered, so the first image remains a valid tracking seed.
        block = np.stack([image[rows] for image in images], axis=-1)
        background[rows] = np.median(block, axis=-1, overwrite_input=True)
    return background


def read_frames(path: Path, indices, cancel: Event | None = None, *, forward: int = 300) -> list[np.ndarray]:
    """Read frames in increasing order with one capture.

    A seek decodes again from the preceding key frame, and recordings from
    small cameras have few key frames. Move forward with grab(), which skips
    the color conversion, unless the next frame is far away.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        images, position = [], 0
        for index in map(int, indices):
            if cancel is not None and cancel.is_set():
                return images
            if index < position or index - position > forward:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise ValueError('Cannot seek to the requested frame.')
                position = index
            while position < index:
                if not cap.grab():
                    raise ValueError(f'Cannot decode frame {position}.')
                position += 1
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Cannot decode frame {index}.')
            images.append(image)
            position += 1
        return images
    finally:
        cap.release()


@contextmanager
def tracking_frames(path: Path, first: int, last: int, cancel: Event, *, prefetch: bool):
    """Read through last inclusively. With prefetch, each image is borrowed
    until the caller advances the iterator. Always join before closing the video.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError('Cannot seek to the selected start frame.')
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rc-decode') if prefetch else nullcontext()
        with pool as worker, closing(_decode(cap, first, last, cancel, worker)) as frames:
            yield frames
    finally:
        cap.release()


def _decode(cap, first, last, cancel, worker):
    if first > last or cancel.is_set():
        return
    pending = worker.submit(cap.read) if worker else None
    spare = None
    for index in range(first, last + 1):
        if cancel.is_set():
            return
        ok, image = pending.result() if pending else cap.read()
        if cancel.is_set():
            return
        if not ok:
            raise ValueError(f'Cannot decode frame {index}. Tracking was not saved.')
        if worker and index < last:
            # While the tracker uses this frame, decode the next one into
            # the previous buffer. Only one read may be in flight.
            pending = worker.submit(cap.read, spare)
            spare = image
        yield index, image
