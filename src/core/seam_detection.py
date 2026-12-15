"""Find measured floor seams near a user-specified Mini-Z grid.

The four seed points provide topology and approximate scale. A suggested pixel
is the intersection of two image features, never just a projected grid point.
All suggestions are provisional until reviewed and calibrated.
"""
from __future__ import annotations

import cv2
import numpy as np

# Resample one tile around each proposed intersection at a common scale.
_PITCH = 48
_HALF = _PITCH // 2
_SEARCH = 9  # slightly less than one fifth of a tile
_OFFSETS = np.arange(-_SEARCH, _SEARCH + 1)


def _axis(patches):
    """Measure one seam coordinate from a strip across several tile teeth."""
    # Average over three samples before comparing the seam to its shoulders.
    p = patches[:, 4:-4, :]
    p = (p[:, :, :-2] + 2*p[:, :, 1:-1] + p[:, :, 2:]) * .25
    j = _HALF - 1 + _OFFSETS
    middle, left, right = p[:, :, j], p[:, :, j-4], p[:, :, j+4]
    groove = np.abs(middle - .5*(left + right))
    step = .6 * np.abs(left - right)
    # Cap the contribution of a bright speck or a passing car. A seam should
    # have support along the other axis and stand out from nearby texture.
    profile = np.minimum(9., np.maximum(groove, step)).mean(axis=1)
    peak = profile.max(axis=1)
    background = np.percentile(profile, 25, axis=1)
    strength = (peak - background) / (background + 1.)
    cutoff = background + .64*(peak - background)
    weights = np.maximum(profile - cutoff[:, None], 0.)
    offset = (weights @ _OFFSETS) / np.maximum(weights.sum(axis=1), 1e-6)
    return offset / _PITCH, strength


def _patches(gray, matrix, grid):
    offsets = np.arange(-_HALF, _HALF + 1, dtype=np.float32) / _PITCH
    kernel = np.stack(np.meshgrid(offsets, offsets), axis=-1)
    xy = grid.astype(np.float32)[:, None, None, :] + kernel
    # Process bounded batches to stay inside cv2.remap's dimension limits.
    side = _PITCH + 1
    uv = cv2.perspectiveTransform(xy.reshape(-1, side, 2), matrix)
    return cv2.remap(gray, uv, None, cv2.INTER_LINEAR).reshape(-1, side, side)


def _measure(gray, matrix, grid, floor):
    patch = _patches(gray, matrix, grid)
    low, center, high = np.percentile(patch, [10, 50, 90], axis=(1, 2))
    # Reject guardrails, clipped patches and regions unlike the seed floor.
    keep = (np.abs(center-floor) < 50) & (low > 0) & (high-low < 55)
    patch = patch[keep].astype(np.float32)
    if not len(patch):
        return np.empty((0, 5))
    dx, sx = _axis(patch)
    dy, sy = _axis(patch.transpose(0, 2, 1))
    shift = np.column_stack((dx, dy))
    quality = np.minimum(sx, sy) * np.sqrt(np.maximum(sx, sy))
    # Reject a missing direction or peaks cut off at the search boundary.
    valid = ((quality > .53) & (np.minimum(sx, sy) > .35)
             & (np.max(np.abs(shift), axis=1) < .17))
    return np.column_stack((grid[keep], shift, quality))[valid]


def detect_seams(frame, corners, cols, rows):
    """Return up to 60 additional [pixel_x, pixel_y, column, row] observations.

    Coordinates are relative to the clockwise seed rectangle's first corner.
    Use a well-spread rectangle for good extrapolation. Low confidence or
    insufficient image evidence yields an empty list.
    """
    if not (1 <= cols <= 64 and 1 <= rows <= 64 and int(cols) == cols and int(rows) == rows):
        return []
    h, w = frame.shape[:2]
    corners = np.asarray(corners, np.float32)
    if (corners.shape != (4, 2) or not np.all((corners >= 0) & (corners < (w, h)))
            or not cv2.isContourConvex(corners) or cv2.contourArea(corners) < 16):
        return []
    seeds = np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]])
    matrix = cv2.getPerspectiveTransform(seeds, corners)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    floor = np.median(_patches(gray, matrix, seeds))

    # Extrapolate less from a small selection. Keep coordinates signed.
    mx, my = min(14, 3*int(cols)), min(14, 3*int(rows))
    iy, ix = np.mgrid[-my:rows+my+1, -mx:cols+mx+1]
    grid = np.column_stack((ix.ravel(), iy.ravel())).astype(np.float64)
    x, y = grid.T
    z = x*matrix[2, 0] + y*matrix[2, 1] + 1.
    uv = cv2.perspectiveTransform(grid[:, None, :], matrix)[:, 0]
    # Estimate local tile pitch in both projected directions. Near the
    # horizon, one direction can be too compressed to distinguish any seams.
    jac = (matrix[:2, :2] - uv[:, :, None]*matrix[2, :2]) / np.maximum(z, 1e-8)[:, None, None]
    pitch = np.linalg.svd(jac, compute_uv=False)
    valid = ((uv[:, 0] > 0) & (uv[:, 0] < w) & (uv[:, 1] > 0) & (uv[:, 1] < h)
             & (z > 0) & (pitch[:, 1] > 7) & (pitch[:, 0] < 1.2*max(h, w))
             & ~(np.isin(x, [0, cols]) & np.isin(y, [0, rows])))
    grid = grid[valid]
    if not len(grid):
        return []
    marks = np.vstack([_measure(gray, matrix, grid[i:i+256], floor)
                       for i in range(0, len(grid), 256)])
    if len(marks) < 5:
        return []
    indices, offsets, quality = marks[:, :2], marks[:, 2:4], marks[:, 4]
    points = cv2.perspectiveTransform((indices + offsets)[:, None, :], matrix)[:, 0]
    # Nearby texture can mimic a crossing. Keep only measurements consistent
    # with the same floor plane, without snapping any pixels onto that plane.
    fitted, _ = cv2.findHomography(np.vstack((points, corners)), np.vstack((indices, seeds)),
                                   cv2.RANSAC, .09, maxIters=500)
    if fitted is None:
        return []
    projected = cv2.perspectiveTransform(points[:, None, :], fitted)[:, 0]
    error = np.linalg.norm(indices - projected, axis=1)
    order = np.argsort(-quality / (1 + 100*error**2))
    keep = [i for i in order if error[i] < .087 and np.all((points[i] >= 0) & (points[i] < (w, h)))]
    if len(keep) < 5:
        return []
    return [[float(points[i, 0]), float(points[i, 1]), int(indices[i, 0]), int(indices[i, 1])]
            for i in keep[:60]]
