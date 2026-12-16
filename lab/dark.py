"""Let Studio's TrafficTracker see dark cars.

Its foreground measures only pixels brighter than the mat. A black car then
shrinks to a few highlights that flicker, or to nothing, and when it is among
the selections the whole group is refused. Here a changed blob whose bright
part is too small is measured from all changed pixels, brighter or darker.
Bright cars keep the original measurement.

traffic-dark        tolerant start + dark bodies
traffic-dark-mask   the same, with the automatic track mask
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from src.core.reid import describe
from src.core.traffic import _Region

from . import start
from .engines import register

LEVEL = 14          # changed: gray differs from the background by more than this
DARK = 10           # darker than the mat
DARK_SHARE = .30    # at least this share of the changed pixels is darker
BRIGHT_SHARE = .45  # a bright region covering this much of the blob stands


class DarkForeground:
    def __init__(self, fg, allowed=None):
        self.fg, self.original, self.allowed = fg, fg.extract, allowed
        self.kernel = np.ones((3, 3), np.uint8)
        fg.extract = self

    def __call__(self, image, prepared=None):
        regions = self.original(image, prepared)
        road = self.fg.road
        W = road.shape[1]
        scale = min(1., W / 1920.)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray, road)
        # Seed blobs from clearly darker pixels only: cheap, and it skips bright cars.
        darker = cv2.compare(cv2.subtract(road, gray), DARK, cv2.CMP_GT)
        darker = cv2.morphologyEx(darker, cv2.MORPH_OPEN, self.kernel)
        changed = cv2.morphologyEx(cv2.compare(diff, LEVEL, cv2.CMP_GT), cv2.MORPH_CLOSE, self.kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(changed, ltype=cv2.CV_32S)
        share = np.bincount(labels[darker > 0], minlength=n)
        added, dropped = [], set()
        for i in np.flatnonzero(share >= 12 * scale**2):
            if i == 0:
                continue
            x, y, w, h, area = (int(v) for v in stats[i])
            if (area < 30 * scale**2 or max(w, h) > .09 * W or w > 7 * h or h > 3 * w
                    or share[i] < DARK_SHARE * area or area < .25 * w * h):
                continue
            point = (x + w / 2, y + h / 2)
            if self.allowed and not self.allowed(point):
                continue
            inside = [k for k, r in enumerate(regions) if x - 2 <= r.point[0] <= x + w + 2 and y - 2 <= r.point[1] <= y + h + 2]
            if sum(regions[k].area for k in inside) > BRIGHT_SHARE * area:
                continue
            roi = np.s_[y:y + h, x:x + w]
            body = labels[roi] == i
            contrast = float(diff[roi][body].mean())
            if contrast < 18:
                continue
            b, g, r = image[roi][body].mean(0)
            k = 100 / max(55., contrast)
            region = _Region(point, (x, y, w, h), area, max(contrast, 46.), ((b - g) * k, (r - g) * k))
            region.vector = describe(image[roi], body)
            dropped.update(inside)
            added.append(region)
        return [r for k, r in enumerate(regions) if k not in dropped] + added


def create(s, mask=False):
    return start.create(s, mask, wrap=DarkForeground)


register("traffic-dark")(lambda s: create(s) if len(s.boxes) > 1 else None)
register("traffic-dark-mask")(lambda s: create(s, True) if len(s.boxes) > 1 else None)
