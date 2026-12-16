"""One car by detection, prediction and audit, instead of template tracking.

Each frame takes the foreground body nearest to the predicted position inside
the scene; the track mask limits only the global search. The prediction follows a flow field learned online from the
car's own earlier laps. While the car is missing, RF-DETR looks at the
predicted position, and after RELOCATE_S at every moving body on the track.
Twice a second RF-DETR also audits the accepted body: a track that fails
AUDITS checks in a row is declared lost rather than reported as observed.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from src.core.hybrid_tracker import HybridTrackSample
from src.core.rf_recovery import ort_detector
from src.core.traffic import _Foreground

from .engines import register
from .trackmask import predicate, track_mask

RELOCATE_S = .3
AUDIT_S = .5
AUDITS = 3


class OnlineFlow:
    """Mean velocity per cell (pixels per second), usable where the car has passed before."""
    def __init__(self, shape, fps):
        self.cell = max(8, round(16 * shape[1] / 1920))
        self.fps = fps
        self.sum = np.zeros((shape[0] // self.cell + 3, shape[1] // self.cell + 3, 3))

    def learn(self, p, v):
        i, j = int(p[1]) // self.cell + 1, int(p[0]) // self.cell + 1
        if 0 < i < self.sum.shape[0] - 1 and 0 < j < self.sum.shape[1] - 1:
            self.sum[i, j] += (v[0], v[1], 1)

    def step(self, p, v):
        i, j = int(p[1]) // self.cell + 1, int(p[0]) // self.cell + 1
        if 0 < i < self.sum.shape[0] - 1 and 0 < j < self.sum.shape[1] - 1:
            s = self.sum[i-1:i+2, j-1:j+2].reshape(-1, 3).sum(0)
            if s[2] >= 3:
                f = s[:2] / s[2]
                # Two lanes in one cell can run in opposite directions.
                if f @ v > 0:
                    v = .65 * v + .35 * f
        return p + v / self.fps, v


class Solo:
    def __init__(self, s):
        self.fps, self.fg = s.fps, _Foreground(s.background)
        self.mask = track_mask(s.background)
        self.allowed = predicate(self.mask)
        self.gray_bg = [cv2.cvtColor(s.background, cv2.COLOR_BGR2GRAY)]
        self.detect = ort_detector.load_detector(coreml=ort_detector.coreml_supported())
        x, y, w, h = s.boxes[0]
        self.p, self.box, self.size = np.array([x + w/2, y + h/2]), s.boxes[0], max(w, h)
        self.v, self.pred, self.pv = np.zeros(2), self.p.copy(), np.zeros(2)
        self.flow = OnlineFlow(s.background.shape, s.fps)
        self.last_t = self.failed = self.calls = 0
        self.lost = False
        self.trail = [(0, self.p.copy())]
        self.initial_samples = [HybridTrackSample(0, tuple(self.p), self.box, "initialized")]

    def _rf(self, image, gray, p, steps, threshold, masked=True):
        self.calls += 1
        hits = self.detect(image, (p[0], p[1], steps), gray, self.gray_bg, multiple=True, threshold=threshold)
        return next((h for h in hits if not masked or self.allowed((h["x"], h["y"]))), None)

    def update(self, image, t, **_):
        gap = t - self.last_t
        self.pred, self.pv = self.flow.step(self.pred, self.pv)
        # The mask can miss a narrow distant lane, so it only limits the global
        # search. Near the prediction, motion continuity and the audit decide.
        everything = self.fg.extract(image)
        regions = [r for r in everything if self.allowed(r.point)]
        gray = None
        found = None
        if not self.lost:
            gate = self.size * (.9 + .35 * min(gap, 12) * 60 / self.fps)
            near = [(math.dist(r.point, self.pred), r) for r in everything if .3 < r.size / self.size < 3]
            near = [n for n in near if n[0] < gate]
            if near:
                r = min(near, key=lambda n: n[0])[1]
                found = r.point, r.box
        if found is None and not self.lost and gap >= 2 and gap <= 1.5 * self.fps:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            h = self._rf(image, gray, self.pred, min(10, 2 + gap // 2), .6, False)
            if h:
                found = (h["x"], h["y"]), tuple(h["bbox"])
        if found is None and (self.lost or gap > RELOCATE_S * self.fps) and t % 3 == 0:
            gray = gray if gray is not None else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            best = None
            for r in sorted(regions, key=lambda r: -r.contrast)[:4]:
                h = self._rf(image, gray, r.point, 2, .8)
                if h and (best is None or h["score"] > best["score"]):
                    best = h
            if best:
                found = (best["x"], best["y"]), tuple(best["bbox"])
                self.trail = []
        if found is not None and not self.lost and t % max(1, round(AUDIT_S * self.fps)) == 0:
            gray = gray if gray is not None else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            self.failed = 0 if self._rf(image, gray, found[0], 1, .5, False) else self.failed + 1
            if self.failed >= AUDITS:
                self.lost, found = True, None
        if found is None:
            x, y, w, h = self.box
            q = self.pred if gap < .5 * self.fps else self.p
            return [HybridTrackSample(t, tuple(map(float, q)), (q[0]-w/2, q[1]-h/2, w, h),
                                      "predicted" if gap <= 3 else "lost")]
        self.lost, self.failed = False, 0 if gap > 1 else self.failed
        self.p, self.box = np.array(found[0], float), found[1]
        self.size = .8 * self.size + .2 * max(self.box[2:])
        self.trail = [q for q in self.trail if t - q[0] <= 5 * self.fps / 60 + 1] + [(t, self.p)]
        if len(self.trail) > 1:
            self.v = (self.trail[-1][1] - self.trail[0][1]) / (self.trail[-1][0] - self.trail[0][0]) * self.fps
            if gap == 1:
                self.flow.learn(self.p, self.v)
        self.pred, self.pv, self.last_t = self.p.copy(), self.v.copy(), t
        return [HybridTrackSample(t, tuple(self.p), self.box, "tracked" if gap == 1 else "reacquired")]


register("solo")(lambda s: Solo(s) if len(s.boxes) == 1 else None)


class Duo:
    """Solo, with Studio's motion lock running beside it for bright cars.

    The two fail in different places: the lock handles a pale car on glare,
    where the detector and the foreground are weak, and Solo recovers long
    losses. Whichever still sees the car restarts the other.
    """
    def __init__(self, s):
        from src.core.motion_lock import MotionLock
        self.solo, self.fps, self.background = Solo(s), s.fps, s.background
        self._new = lambda image, box: MotionLock.try_create(image, box, self.background, self.fps)
        self.lock = self._new(s.first, s.boxes[0])
        self.lock_t, self.lock_last = 0, 0
        self.initial_samples = self.solo.initial_samples
        self.taken = self.restarted = 0

    def update(self, image, t, **_):
        a = self.solo
        # A restarted lock counts frames from its own first frame.
        k = self.lock.update(image, t - self.lock_t) if self.lock else None
        # Off the mask, trust the lock only where the car is expected.
        seen = k is not None and k.observed and (
            a.allowed(k.point) or math.dist(k.point, a.pred) < 2 * a.size)
        if seen:
            self.lock_last = t
        out = a.update(image, t)
        if out[0].observed:
            if t - self.lock_last > .5 * self.fps and t % max(1, round(.5 * self.fps)) == 0 and a.failed == 0:
                lock = self._new(image, a.box)
                if lock:
                    self.lock, self.lock_t, self.lock_last = lock, t, t
                    self.restarted += 1
            return out
        if not seen or a.lost:
            return out
        self.taken += 1
        a.p, a.box = np.array(k.point, float), tuple(k.bbox)
        a.size = .8 * a.size + .2 * max(a.box[2:])
        a.trail = [q for q in a.trail if t - q[0] <= 5 * self.fps / 60 + 1] + [(t, a.p)]
        if len(a.trail) > 1:
            a.v = (a.trail[-1][1] - a.trail[0][1]) / (a.trail[-1][0] - a.trail[0][0]) * self.fps
        a.pred, a.pv, a.last_t = a.p.copy(), a.v.copy(), t
        return [HybridTrackSample(t, tuple(a.p), a.box, "tracked")]


register("duo")(lambda s: Duo(s) if len(s.boxes) == 1 else None)
