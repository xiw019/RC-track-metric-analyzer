"""Register a drifting phone video to one reference view of the track plane.

Only the reference image and the frame being measured are held in memory.
Transforms operate in the original video pixel grid, before lens rectification.
"""
from pathlib import Path

import cv2
import numpy as np


def _small(frame):
    h, w = frame.shape[:2]
    ratio = min(1., 896 / max(h, w))
    if ratio < 1.:
        # Pixel centres, not the outer corners, define OpenCV image coordinates.
        frame = cv2.resize(frame, (round(w * ratio), round(h * ratio)),
                           interpolation=cv2.INTER_LINEAR)
    return frame


def _floor_mask(frame, anchors):
    """Find the dominant floor-like surface around the calibration rectangle."""
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if len(anchors) >= 3:
        points = np.rint(anchors).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(points), 255)
    if cv2.countNonZero(mask) < 12:
        # Generic fallback for recordings without an explicit floor reference.
        mask[h // 5:, :] = 255
        return mask
    color = np.median(frame[mask != 0], axis=0)
    road = cv2.inRange(frame, np.maximum(color - 27, 0), np.minimum(color + 51, 255))
    # Include high contrast rail corners adjacent to the floor, while excluding
    # the upper background and isolated moving people or reflections.
    k = max(7, (max(w, h) // 23) | 1)
    nearby = cv2.blur(road, (k, k)) > 140
    labels, components = cv2.connectedComponents(nearby.astype(np.uint8))
    votes = np.bincount(components[mask != 0], minlength=labels)
    if labels > 1 and votes[1:].max() > 0:
        selected = components == 1 + votes[1:].argmax()
        if selected.mean() > .07:
            margin = max(3, k-4)
            return cv2.dilate(selected.astype(np.uint8)*255, np.ones((margin, margin), np.uint8))
    mask[h // 5:, :] = 255
    return mask


def _seeds(frame, gray, anchors):
    mask = _floor_mask(frame, anchors)
    # A dispersed set of corners gives a better-conditioned projective fit.
    return cv2.goodFeaturesToTrack(gray, 280, .007, max(5, gray.shape[1] / 65),
                                   mask=mask, blockSize=5)


def _register(base, gray, seeds):
    h, w = gray.shape
    args = dict(winSize=(19, 19), maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, .025))
    tracked, ok, err = cv2.calcOpticalFlowPyrLK(base, gray, seeds, None, **args)
    keep = (ok.ravel() == 1) & (err.ravel() < 20)
    if keep.sum() < 12:
        return None
    current = tracked[keep]
    original = seeds[keep]
    back, ok, _ = cv2.calcOpticalFlowPyrLK(gray, base, current, None, **args)
    keep = (ok.ravel() == 1) & (np.linalg.norm(back[:, 0] - original[:, 0], axis=1) < .9)
    current = current[keep]
    original = original[keep]
    if len(current) < max(12, len(seeds) * .32):
        return None
    transform, used = cv2.findHomography(current, original, cv2.RANSAC, 1.6,
                                         maxIters=250, confidence=.995)
    if transform is None or not np.isfinite(transform).all():
        return None
    good = used.ravel() != 0
    if good.sum() < max(12, .55 * len(current)):
        return None
    if cv2.contourArea(cv2.convexHull(original[good])) < .035 * w * h:
        return None
    corners = np.float32([[[0, 0], [w, 0], [w, h], [0, h]]])
    warped = cv2.perspectiveTransform(corners, transform)
    if not np.all(np.isfinite(warped)) or np.max(np.abs(warped - corners)) > .25 * max(w, h):
        return None
    return transform


def align_frames(path: str | Path, reference: int, anchor_points: list, stop=None,
                 *, frame_range: tuple[int, int] | None = None, finish_frame: int | None = None,
                 progress=None):
    """Return per-frame native-pixel homographies to reference and a validity mask.

    anchor_points are track-plane image coordinates in the reference frame.
    Unreliable entries are identity placeholders, not valid measurements.
    Only register the inclusive analysis range and any separate finish reference.
    Keep source indices so calibration points never need a time offset.
    stop may be a threading.Event or a callable. Cancellation raises InterruptedError.
    progress receives the completed fraction of the range before each frame.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        cancelled = getattr(stop, 'is_set', stop)
        if cancelled is not None and cancelled():
            raise InterruptedError("Frame alignment cancelled")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not 0 <= reference < n:
            raise ValueError("Invalid recording or reference frame")
        first, last = frame_range if frame_range is not None else (0, n - 1)
        if not 0 <= first <= last < n or (finish_frame is not None and not 0 <= finish_frame < n):
            raise ValueError("Invalid alignment range or finish frame")
        if reference and not cap.set(cv2.CAP_PROP_POS_FRAMES, reference):
            raise ValueError("Cannot seek to the reference frame")
        ok, image = cap.read()
        if not ok:
            raise ValueError("Cannot decode reference frame")
        frame = _small(image)
        base = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sx, sy = base.shape[1] / image.shape[1], base.shape[0] / image.shape[0]
        down = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])
        up = np.linalg.inv(down)
        points = np.asarray(anchor_points, dtype=float).reshape(-1, 2)
        if not np.isfinite(points).all():
            raise ValueError("Invalid floor reference points")
        anchors = (points + .5) * (sx, sy) - .5
        seeds = _seeds(frame, base, anchors)
        transforms = np.repeat(np.eye(3)[None], n, axis=0)
        reliable = np.zeros(n, dtype=bool)
        reliable[reference] = True
        if seeds is None or len(seeds) < 12:
            return transforms, reliable

        def register(i):
            if cancelled is not None and cancelled():
                raise InterruptedError("Frame alignment cancelled")
            ok, image = cap.read()
            if not ok:
                return False
            gray = cv2.cvtColor(_small(image), cv2.COLOR_BGR2GRAY)
            transform = _register(base, gray, seeds)
            if transform is not None:
                native = up @ transform @ down
                transforms[i] = native / native[2, 2]
                reliable[i] = True
            return True

        # Direct registration avoids accumulating error over successive laps.
        begin = first + 1 if reference == first else first
        if begin <= last and begin != reference + 1 and not cap.set(cv2.CAP_PROP_POS_FRAMES, begin):
            raise ValueError("Cannot seek to the alignment range")
        for i in range(begin, last + 1):
            if progress is not None:
                progress((i - first) / (last - first + 1))
            if i == reference:
                cap.grab()
                continue
            if not register(i):
                break
        if (finish_frame is not None and finish_frame != reference
                and not first <= finish_frame <= last):
            if cap.set(cv2.CAP_PROP_POS_FRAMES, finish_frame):
                register(finish_frame)
        return transforms, reliable
    finally:
        cap.release()
