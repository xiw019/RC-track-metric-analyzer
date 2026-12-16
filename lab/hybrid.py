"""Hybrid engines built on Studio's TrafficTracker.

traffic-mask      foreground outside the automatic track mask is ignored
traffic-rf        a missing car is searched with RF-DETR in a crop around its
                  predicted position, every frame of a short gap; a hit joins
                  the foreground regions, so the tracker's own gates decide
traffic-mask-rf   both
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from src.core.traffic import TrafficTracker, _measure
from src.core.rf_recovery import ort_detector

from .engines import register
from .session import Session
from .trackmask import predicate, track_mask

RF_MAX_GAP_S = 1.0   # search this long after a loss, then leave it to the tracker
RF_THRESHOLD = .5


class _RFRegions:
    """Wraps foreground.extract to add detector hits for missing cars."""
    def __init__(self, tracker, session: Session, allowed):
        self.tracker, self.allowed = tracker, allowed
        self.extract = tracker.foreground.extract
        self.predict = ort_detector.load_detector(coreml=ort_detector.coreml_supported())
        bg = cv2.cvtColor(session.background, cv2.COLOR_BGR2GRAY)
        self.backgrounds = [bg]
        self.max_gap = RF_MAX_GAP_S * session.fps
        self.calls = 0
        tracker.foreground.extract = self

    def __call__(self, image, prepared=None):
        regions = self.extract(image, prepared)
        gain = self.tracker.foreground.gain
        missing = [c for c in self.tracker.cars if 2 <= c.gap <= self.max_gap]
        if not missing:
            return regions
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for car in missing:
            cx, cy = car.center
            steps = min(10, max(1, round(car.gap / 2)))
            self.calls += 1
            hit = self.predict(image, (cx, cy, steps), gray, self.backgrounds, multiple=False, threshold=RF_THRESHOLD)
            if not hit or (self.allowed and not self.allowed((hit["x"], hit["y"]))):
                continue
            if any(math.dist(r.point, (hit["x"], hit["y"])) < .5 * car.size for r in regions):
                continue  # the foreground already has it
            x, y, w, h = (int(round(v)) for v in hit["bbox"])
            x, y = max(x, 0), max(y, 0)
            roi = np.s_[y:y + max(h, 2), x:x + max(w, 2)]
            g = gain[roi]
            body = g > 10
            if not body.any():
                continue
            colors, gains = image[roi][body].reshape(-1, 3), g[body].astype(np.float32)
            regions.append(_measure((hit["x"], hit["y"]), (x, y, max(w, 2), max(h, 2)), colors, gains))
        return regions


def _make(session: Session, mask: bool, rf: bool):
    allowed = predicate(track_mask(session.background)) if mask else None
    tracker = TrafficTracker.try_create(session.first, session.boxes, session.background, session.fps, allowed,
                                        frame_count=session.frames)
    if tracker is None:
        return None
    if rf:
        tracker.rf = _RFRegions(tracker, session, allowed)
    if allowed:
        update = tracker.update
        tracker.update = lambda image, t, **kw: update(image, t, allowed=allowed, **kw)
        # Studio prefetches foreground in another thread with this prepare.
    return tracker


register("traffic-mask")(lambda s: _make(s, True, False))
register("traffic-rf")(lambda s: _make(s, False, True))
register("traffic-mask-rf")(lambda s: _make(s, True, True))
