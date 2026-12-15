"""Sequential decoding for a selected range of source frames."""
from __future__ import annotations

from collections import deque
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
                if cancel is not None and cancel.is_set():
                    return images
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
def tracking_frames(path: Path, first: int, last: int, cancel: Event, *, prefetch: bool, prepare=None):
    """Read through last inclusively. With prefetch, each image is borrowed
    until the caller advances the iterator. Always join before closing the video.

    With prepare, each item is (index, image, prepare(image)). With prefetch,
    prepare runs in the decode thread, at the same time as the caller.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError('Cannot seek to the selected start frame.')
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rc-decode') if prefetch else nullcontext()
        with pool as worker, closing(_decode(cap, first, last, cancel, worker, prepare)) as frames:
            yield frames
    finally:
        cap.release()


def _decode(cap, first, last, cancel, worker, prepare=None):
    if first > last or cancel.is_set():
        return
    if prepare is not None and worker is not None:
        yield from _decode_prepared(cap, first, last, cancel, worker, prepare)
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
        yield (index, image) if prepare is None else (index, image, prepare(image))


def _decode_prepared(cap, first, last, cancel, worker, prepare, ahead=3, threads=1):
    """Decode in order in one thread. Prepare the frames in other threads, at
    the same time as the caller works. Each frame in flight has its own image."""
    helpers = ThreadPoolExecutor(max_workers=threads, thread_name_prefix='rc-prepare')

    def read():
        ok, image = cap.read()
        return ok, image, (helpers.submit(prepare, image) if ok else None)

    queue = deque()
    try:
        queue.extend(worker.submit(read) for _ in range(min(ahead, last - first + 1)))
        following = first + len(queue)
        for index in range(first, last + 1):
            if cancel.is_set():
                return
            ok, image, prepared = queue.popleft().result()
            if not ok:
                raise ValueError(f'Cannot decode frame {index}. Tracking was not saved.')
            if following <= last:
                queue.append(worker.submit(read))
                following += 1
            prepared = prepared.result()
            if cancel.is_set():
                return
            yield index, image, prepared
    finally:
        # The video closes after this. Wait for reads that are in flight.
        for pending in queue:
            pending.cancel()
        for pending in queue:
            if not pending.cancelled():
                pending.exception()
        helpers.shutdown(wait=True, cancel_futures=True)
