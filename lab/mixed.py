"""Bright cars in Studio's TrafficTracker, each dark car in its own Solo lane.

A selection is dark when its changed pixels are on average hardly brighter than
the mat. Over one second this separates the black car (at most +29 gray levels
in the race studied) from all others (at least +50). TrafficTracker cannot measure such a car, and
refuses the whole group because of it. Solo follows any changed body near the
prediction and recovers with RF-DETR. Bodies owned by the other cars are
excluded, a body that stays bright for half a second is given up as another
car, and the box may leave the track mask only briefly.

engines: mixed, and mixed-learn with Studio's per-recording appearance learning
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from src.core.hybrid_tracker import HybridTrackSample

from . import start
from .engines import register
from .solo import Solo

SEED_GAIN = 30.   # one frame is noisy: bright cars start at 34 here, the black car at most at 27
DARK_GAIN = 40.
AUDIT_WINDOW_S = .5
OFF_TRACK_S = .5


class Blob:
    __slots__ = ("point", "box", "size", "area", "contrast", "gain")

    def __init__(self, box, area, contrast, gain):
        x, y, w, h = box
        self.box, self.area, self.contrast, self.gain = box, area, contrast, gain
        self.point, self.size = (x + w / 2, y + h / 2), max(w, h)


def _gain(signed):
    changed = signed[np.abs(signed) > 14]
    return float(changed.mean()) if changed.size > 14 else 0.


def seed_gains(s):
    road = cv2.cvtColor(s.background, cv2.COLOR_BGR2GRAY).astype(np.int16)
    signed = cv2.cvtColor(s.first, cv2.COLOR_BGR2GRAY).astype(np.int16) - road
    return [_gain(signed[max(int(y), 0):int(y + h), max(int(x), 0):int(x + w)]) for x, y, w, h in s.boxes]


class Changed:
    """Moving bodies from brighter and darker pixels alike."""
    def __init__(self, background):
        self.road = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
        self.kernel = np.ones((3, 3), np.uint8)
        self.scale = min(1., background.shape[1] / 1920.)

    def extract(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray, self.road)
        mask = cv2.morphologyEx(cv2.compare(diff, 14, cv2.CMP_GT), cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        out = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < 35 * self.scale**2 or max(w, h) > .09 * gray.shape[1] or w > 7 * h or h > 3 * w or area < .25 * w * h:
                continue
            roi = np.s_[y:y + h, x:x + w]
            body = labels[roi] == i
            signed = gray[roi][body].astype(np.int16) - self.road[roi][body]
            out.append(Blob((x, y, w, h), area, float(np.abs(signed).mean()), _gain(signed)))
        return out


class DarkSolo(Solo):
    def __init__(self, s, changed):
        super().__init__(s)
        self.fg = self
        self.changed, self.others, self.blobs = changed, [], []
        self.in_track = self.allowed
        self.road = changed.road
        self.gains, self.on_track, self.given_up = [], 0, 0
        self.allowed = lambda p: self.in_track(p) and self._dark_at(p)

    def _free(self, p):
        return not any(math.dist(p, q) < .5 * max(size, self.size) for q, size in self.others)

    def _dark_at(self, p):
        """Global search only: the body there must look dark."""
        near = min(self.blobs, key=lambda b: math.dist(b.point, p), default=None)
        return near is not None and math.dist(near.point, p) < near.size and near.gain < DARK_GAIN

    def extract(self, image):
        return [b for b in self.blobs if self._free(b.point)]

    def _rf(self, image, gray, p, steps, threshold, masked=True):
        self.calls += 1
        hits = self.detect(image, (p[0], p[1], steps), gray, self.gray_bg, multiple=True, threshold=threshold)
        hits = [h for h in hits if self._free((h["x"], h["y"])) and (not masked or self.allowed((h["x"], h["y"])))]
        return min(hits, key=lambda h: math.dist((h["x"], h["y"]), p), default=None)


    def update(self, image, t, **_):
        out = super().update(image, t)
        if not out[0].observed:
            return out
        p = out[0].point
        if self.in_track(p):
            self.on_track = t
        x, y, w, h = (int(v) for v in out[0].bbox)
        roi = np.s_[max(y, 0):y + h, max(x, 0):x + w]
        signed = cv2.cvtColor(image[roi], cv2.COLOR_BGR2GRAY).astype(np.int16) - self.road[roi] if image[roi].size else np.zeros(0)
        self.gains = [g for g in self.gains if t - g[0] < AUDIT_WINDOW_S * self.fps] + [(t, _gain(signed))]
        bright = len(self.gains) > .6 * AUDIT_WINDOW_S * self.fps and np.median([g for _, g in self.gains]) > DARK_GAIN
        if bright or t - self.on_track > OFF_TRACK_S * self.fps:
            # Another car or a spectator: give it up and search the track.
            self.lost, self.gains, self.on_track = True, [], t
            self.given_up += 1
            out = [HybridTrackSample(t, p, out[0].bbox, "lost")]
        return out


class Mixed:
    def __init__(self, s, dark, learn=False):
        from dataclasses import replace
        self.dark = dark
        self.bright = [i for i in range(len(s.boxes)) if i not in dark]
        self.tracker = start.create(replace(s, boxes=[s.boxes[i] for i in self.bright]), learn=learn)
        if self.tracker is None:
            raise ValueError("bright cars refused")
        self.foreground = self.tracker.foreground
        self.changed = Changed(s.background)
        self.solos = [DarkSolo(replace(s, boxes=[s.boxes[i]]), self.changed) for i in dark]
        self.n = len(s.boxes)
        self.initial_samples = [HybridTrackSample(0, (x + w/2, y + h/2), (x, y, w, h), "initialized") for x, y, w, h in s.boxes]

    def update(self, image, t, **kw):
        out = [None] * self.n
        for i, r in zip(self.bright, self.tracker.update(image, t, **kw)):
            out[i] = r
        blobs = self.changed.extract(image)
        for i, solo in zip(self.dark, self.solos):
            solo.blobs = blobs
            solo.others = [(r.point, max(r.bbox[2:])) for r in out if r is not None and r.observed]
            out[i] = solo.update(image, t)[0]
        return out


def _make(s, learn=False):
    dark = [i for i, g in enumerate(seed_gains(s)) if g < SEED_GAIN]
    if len(s.boxes) < 2:
        return None
    if not dark or len(s.boxes) - len(dark) < 2:
        return start.create(s, learn=learn)
    return Mixed(s, dark, learn)


register("mixed")(_make)
register("mixed-learn")(lambda s: _make(s, True))
