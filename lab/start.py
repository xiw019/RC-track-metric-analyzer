"""Tolerant start for Studio's TrafficTracker.

TrafficTracker.try_create refuses the whole group when one selection does not
match a clean bright region: a dark car with few bright pixels, or two
touching cars seen as one region. Studio then falls back to JointTracker for
every car. Here only the odd selections get a seed measured from their own box.
The tracker itself is unchanged.

traffic-start        tolerant start
traffic-start-mask   the same, with the automatic track mask
"""
from __future__ import annotations

import math

import numpy as np

from src.core.traffic import TrafficTracker, _Foreground, _measure

from .engines import register
from .trackmask import predicate, track_mask


def _from_box(image, gain, box):
    """Seed from the bright changed pixels inside a selection, or None."""
    x, y, w, h = (int(round(v)) for v in box)
    x, y = max(x, 0), max(y, 0)
    roi = np.s_[y:y + max(h, 2), x:x + max(w, 2)]
    body = gain[roi] > 20
    if np.count_nonzero(body) < 10:
        return None
    rows, cols = np.nonzero(body)
    # Trim stray pixels of a neighbour at the edge of the box.
    x0, x1 = np.percentile(cols, [3, 97]).astype(int)
    y0, y1 = np.percentile(rows, [3, 97]).astype(int)
    tight = (x + int(x0), y + int(y0), int(x1 - x0) + 1, int(y1 - y0) + 1)
    centre = tight[0] + tight[2] / 2, tight[1] + tight[3] / 2
    return _measure(centre, tight, image[roi][body], gain[roi][body].astype(np.float32))


def create(s, mask=False, wrap=None, learn=False):
    allowed = predicate(track_mask(s.background)) if mask else None
    fg = _Foreground(s.background)
    if wrap:
        wrap(fg, allowed)
    regions = fg.extract(s.first)
    if np.count_nonzero(fg.gain > 32) > .18 * fg.road.size:
        return None  # camera moved: there is no usable background
    plausible = [r for r in regions if r.contrast >= (46 if wrap else 48) and r.size <= .09 * fg.road.shape[1]
                 and r.area >= .23 * r.box[2] * r.box[3] and (not allowed or allowed(r.point))]
    nearest = []
    for x, y, w, h in s.boxes:
        c, size = (x + w / 2, y + h / 2), max(w, h)
        r = min(plausible, key=lambda r: math.dist(r.point, c), default=None)
        ok = (r is not None and math.dist(r.point, c) <= .36 * size and .4 * size <= r.size <= 1.5 * size
              and r.area >= .1 * w * h)
        nearest.append(r if ok else None)
    seeds, odd = [], 0
    for box, r in zip(s.boxes, nearest):
        if r is None or sum(q is r for q in nearest) > 1:
            r = _from_box(s.first, fg.gain, box)
            odd += 1
            if r is None:
                return None
        seeds.append(r)
    tracker = TrafficTracker(s.first, s.boxes, fg, s.fps, seeds, plausible, learn, s.frames)
    tracker.odd_seeds = odd
    if allowed:
        update = tracker.update
        tracker.update = lambda image, t, **kw: update(image, t, allowed=allowed, **kw)
    return tracker


register("traffic-start")(lambda s: create(s) if len(s.boxes) > 1 else None)
register("traffic-start-mask")(lambda s: create(s, True) if len(s.boxes) > 1 else None)
