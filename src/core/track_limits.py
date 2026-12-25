"""Find the outer edge of an RCP mat in calibrated floor coordinates."""
from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

from .drivable import DriveMask


GLARE = 185     # Brightest green value of a mat under glare. White rails start at 170.


class FloorGeometry(Protocol):
    matrix: np.ndarray
    lens: dict | None
    corners: np.ndarray


def detect_limits(frame: np.ndarray, plane: FloorGeometry) -> DriveMask | None:
    """Look beyond the selected tiles. The calibration rectangle may be inside a lane."""
    low, high = plane.corners.min(axis=0), plane.corners.max(axis=0)
    span = high - low
    margin = max(4., span.max() * .65)
    if not np.isfinite(span).all() or span.max() > 40:
        return None
    start = low - margin
    ppm = min(72., 1280 / (span.max() + 2 * margin))
    size = tuple(np.ceil((span + 2 * margin) * ppm).astype(int))
    scale = np.array([[ppm, 0, -start[0] * ppm], [0, ppm, -start[1] * ppm], [0, 0, 1]])
    if plane.lens:
        lens = plane.lens
        if frame.shape[:2] != (lens['height'], lens['width']):
            return None
        frame = cv2.undistort(frame, np.float64(lens['K']), np.float64(lens['D']))
    # Saturated green padding cannot be mistaken for dark floor or rails.
    image = cv2.warpPerspective(frame, scale @ plane.matrix, size, borderValue=(0, 255, 0))
    seeds = ((plane.corners - start) * ppm).round().astype(np.int32)
    boundary = _mat_boundary(image, seeds, ppm)
    if boundary is None:
        return None
    return DriveMask(outer=(boundary / ppm + start).round(4).tolist())


def _extent(rows, anchors, ppm):
    """Find a pair of edges outside the known tiles, even with partial occlusion."""
    counts = rows.sum(axis=1).astype(float)
    peak = counts.max()
    if peak < ppm:
        return None
    # Contrast between neighbouring strips favours a continuous edge over
    # isolated posts. A strip is narrower than a single tile.
    strip = round(.32 * ppm)
    mean = np.convolve(counts, np.ones(strip) / strip, mode='valid')
    change = mean[strip:] - mean[:-strip]
    pos = np.arange(len(change)) + strip

    def edge(sign, anchor):
        inside = mean[strip:] if sign == 1 else mean[:-strip]
        outside = mean[:-strip] if sign == 1 else mean[strip:]
        valid = ((sign * (pos - anchor) < .12 * ppm) &
                 (inside > .31 * peak) & (outside < .55 * peak))
        score = np.where(valid, sign * change + .18 * inside, 0)
        return pos[score.argmax()] if score.max() > .26 * peak else None

    lo, hi = edge(1, anchors.min()), edge(-1, anchors.max())
    if lo is None or hi is None or hi - lo < 1.8 * ppm:
        return None
    return lo, hi


def _mat_boundary(image, seeds, ppm):
    def disk(metres):
        n = 2 * max(1, round(ppm * metres)) + 1
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))

    # Red foam often looks pink in bright light. Keep it separate from neutral tiles.
    b, g, r = cv2.split(cv2.GaussianBlur(image, (3, 3), 0).astype(np.int16))
    red = (r > 70) & (r - g > 30) & (r - b > 12) & ((b >= g - 8) | (r - g > 70))
    neutral = (np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)) < 36
    white = neutral & (g >= 170)
    seed = cv2.fillConvexPoly(np.zeros(g.shape, np.uint8), cv2.convexHull(seeds), 1)
    sample = g[(seed != 0) & neutral]
    if len(sample) < .5 * seed.sum():
        return None
    # Glare can make a far lane much brighter than the calibrated tiles. Allow for it first.
    # A floor beside the mat can be as bright, so then keep close to the shade of the tiles.
    foam = neutral & ~red & (g >= 12)
    strict = min(GLARE, np.percentile(sample, 85) + 30)
    bright = cv2.dilate((red | white).astype(np.uint8), disk(.3))
    for ceiling in (GLARE, strict):
        surface = (foam & (g < ceiling)).astype(np.uint8)
        polygon = _outline(surface, seed, seeds, red, white, b > g + 8, ppm, disk)
        if polygon is None:
            continue
        ring = cv2.polylines(np.zeros_like(seed), [polygon], True, 1)
        if ceiling == strict or bright[ring > 0].mean() > .5:
            return polygon
    return None


def _outline(surface, seed, seeds, red, white, pink, ppm, disk):
    # Disconnect narrow bridges to furniture before joining lanes across the rails.
    mat = cv2.morphologyEx(surface, cv2.MORPH_OPEN, disk(.19))
    mat = cv2.morphologyEx(mat, cv2.MORPH_CLOSE, disk(.095))
    count, labels = cv2.connectedComponents(mat)
    if count < 2:
        return None
    overlap = np.bincount(labels[seed != 0], minlength=count)
    k = 1 + int(overlap[1:].argmax())
    if overlap[k] < .48 * seed.sum():
        return None

    floor = (labels == k).astype(np.uint8)
    # The tile axes are parallel after projection. Follow broad rows and
    # columns of mat, cutting narrow connections to door frames and posts.
    for axis in (1, 0):
        rows = floor if axis else floor.T
        bounds = _extent(rows, seeds[:, axis], ppm)
        if bounds is None:
            return None
        lo, hi = bounds
        rows[:lo] = 0
        rows[hi+1:] = 0
    x, y, w, h = cv2.boundingRect(floor)
    if floor.sum() < .5 * w * h:
        return None
    # Restore pieces behind a thin fence or tape within the detected extent.
    floor[y:y+h, x:x+w] = surface[y:y+h, x:x+w]
    near = cv2.dilate(floor, disk(.15))
    edge = near - cv2.erode(floor, disk(.14))
    # Require evidence of both kinds of rail near the mat.
    # A plain grey rectangle surrounded by a bright floor is insufficient.
    if (np.count_nonzero(red & near) < .055 * ppm**2
            or np.count_nonzero(white & near) < .12 * ppm**2
            or np.count_nonzero(red & edge) < .025 * ppm**2):
        return None
    # Allow room for a car centre above the floor and small registration errors.
    # Bright curved rails can be separated from the mat by foreground tape.
    distance = cv2.distanceTransform(1 - floor, cv2.DIST_L2, 3)
    floor |= red & ((distance < .18 * ppm) | (pink & (distance < .49 * ppm)))
    padded = cv2.dilate(floor, disk(.16))
    contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    polygon = cv2.approxPolyDP(cv2.convexHull(contour), .08 * ppm, True)[:, 0, :]
    if not 4 <= len(polygon) <= 128:
        return None
    return polygon
