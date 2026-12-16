"""Find the drivable floor without calibration: the large dark mat region of the background.

Perspective flattens distant lanes to a few pixels in height but not in
width, so the opening that removes dark clothes is wide and flat. Pieces are
then joined across the rails, only the largest joined region is kept, and the
infield is filled. Limits were set on 1920 px recordings and scale with width.
"""
from __future__ import annotations

import cv2
import numpy as np


def _ellipse(w, h):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(w) | 1, int(h) | 1))


def rails(background: np.ndarray) -> np.ndarray:
    """Red RCP corner rails. No other large object in a room has this hue, so they anchor the track."""
    h, sat, v = cv2.split(cv2.cvtColor(background, cv2.COLOR_BGR2HSV))
    red = (((h >= 165) | (h <= 4)) & (sat > 95) & (v > 90)).astype(np.uint8) * 255
    return cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _railed(labels, n, stats, red, scale, share=.005):
    """Regions bordered by red rails: more than a trace (`share`) of the best region's rail pixels."""
    # Two lanes share the rail between them, so count each region on its own.
    count = np.zeros(n)
    k = _ellipse(45 * scale, 31 * scale)
    for i in range(1, n):
        count[i] = cv2.countNonZero(cv2.bitwise_and(cv2.dilate((labels == i).astype(np.uint8) * 255, k), red))
    if not count.any():  # no RCP rails in view: fall back to size
        count[1:] = stats[1:, cv2.CC_STAT_AREA]
    return np.isin(labels, np.flatnonzero(count >= share * count.max())).astype(np.uint8) * 255


def track_mask(background: np.ndarray, open_w=45, open_h=9, join=33, margin=13, cut=75, min_fraction=.0006) -> np.ndarray:
    s = background.shape[1] / 1920.
    red = rails(background)
    hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)
    # Glossy distant mats reflect the windows. Grow from certain mat into
    # connected, somewhat brighter grey.
    seed = (hsv[..., 2] < 120) & (hsv[..., 1] < 70)
    dark = ((hsv[..., 2] < 160) & (hsv[..., 1] < 70)).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _ellipse(open_w * s, open_h * s))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    keep = 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= min_fraction * dark.size)
    share = np.bincount(labels.ravel(), seed.ravel(), minlength=n) / np.maximum(1, stats[:, cv2.CC_STAT_AREA])
    keep = [k for k in keep if share[k] > .3]
    mask = np.isin(labels, keep).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse(join * s, join * s * .6))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return np.full(background.shape[:2], 255, np.uint8)
    mask = _railed(labels, n, stats, red, s)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    # Cut narrow leaks, such as a bright strip between the mat and a window.
    body = cv2.morphologyEx(filled, cv2.MORPH_OPEN, _ellipse(cut * s * 2, cut * s))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(body)
    if n > 1:
        body = _railed(labels, n, stats, red, s)
        # Restore the mat's own corners, but nothing further away.
        filled = cv2.bitwise_and(filled, cv2.dilate(body, _ellipse(cut * s * .6, cut * s * .3)))
    return cv2.dilate(filled, _ellipse(margin * s, margin * s))


def predicate(mask: np.ndarray):
    h, w = mask.shape

    def allowed(point, *_):
        x, y = int(point[0]), int(point[1])
        return 0 <= x < w and 0 <= y < h and mask[y, x] > 0
    return allowed
