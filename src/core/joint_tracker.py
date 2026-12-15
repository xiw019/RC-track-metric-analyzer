"""Joint tracking for a fixed roster of manually selected cars.

Use ByteTrack's two association passes on a shared set of detections. Only
high-confidence boxes may revive lost tracks. Weak boxes can maintain a
live track but cannot update its identity. Unselected cars never create IDs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .hybrid_tracker import (
    BackgroundMotionDetector, BBox, HybridSingleObjectTracker, HybridTrackSample, Point,
)
from .mot import _hungarian
from .motion_lock import MotionLock


def _variances(size, fps):
    if size <= 0 or fps <= 0:
        raise ValueError("Positive object size and frame rate required.")
    step = min(2.5, max(.25, 30. / fps))
    measurement = max(.75, .065 * size) ** 2
    acceleration = max(.45, .14 * size * step**1.5) ** 2
    return measurement, acceleration, (size * step) ** 2


class KalmanCV:
    """Constant-velocity filter in pixels and frames, with white acceleration.

    Both axes share the same position/velocity covariance. The two columns
    of the state are independent x and y filters. Call predict once per
    frame and only call correct when a measurement is available.
    """
    def __init__(self, point: Point, size: float = 20., fps: float = 30.):
        self._state = np.array([point, (0., 0.)], dtype=float)
        self._r, self._q, velocity_var = _variances(size, fps)
        self._cov = np.diag([self._r, velocity_var])

    @property
    def position(self) -> Point:
        return tuple(map(float, self._state[0]))

    @property
    def velocity(self) -> Point:
        return tuple(map(float, self._state[1]))

    @property
    def uncertainty(self) -> float:
        return math.sqrt(self._cov[0, 0])

    def predict(self, dt: float = 1.) -> Point:
        if dt <= 0:
            raise ValueError("Time must advance.")
        transition = np.array([[1., dt], [0., 1.]])
        noise = self._q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        self._state = transition @ self._state
        self._cov = transition @ self._cov @ transition.T + noise
        return self.position

    def correct(self, point: Point) -> Point:
        gain = self._cov[:, 0] / (self._cov[0, 0] + self._r)
        self._state += np.outer(gain, point - self._state[0])
        self._cov -= np.outer(gain, self._cov[0])
        return self.position


class MotionIMM:
    """Interacting smooth and maneuvering Kalman filters in image space.

    Each mode uses the same [x, y, vx, vy] state with a different acceleration
    variance. Keep the full covariance because mode mixing couples the axes.
    """
    def __init__(self, point: Point, size: float = 20., fps: float = 30.):
        r, q, velocity_var = _variances(size, fps)
        self._fps = fps
        self._r = r * np.eye(2)
        self._q = (q * .25, q * 6.25)
        self._states = np.tile([*point, 0., 0.], (2, 1))
        self._cov = np.stack([np.diag([r, r, velocity_var, velocity_var])] * 2)
        self._stationary = np.array([.75, .25])
        self._weights = self._stationary.copy()

    @property
    def mode_probabilities(self) -> tuple[float, float]:
        """Probability of smooth motion and of a maneuver, respectively."""
        return tuple(map(float, self._weights))

    @property
    def position(self) -> Point:
        return tuple(map(float, self._weights @ self._states[:, :2]))

    @property
    def velocity(self) -> Point:
        return tuple(map(float, self._weights @ self._states[:, 2:]))

    @property
    def uncertainty(self) -> float:
        offset = self._states[:, :2] - self.position
        spread = self._cov[:, 0, 0] + self._cov[:, 1, 1] + (offset**2).sum(axis=1)
        return math.sqrt(float(self._weights @ spread) / 2.)

    def predict(self, dt: float = 1.) -> Point:
        if dt <= 0:
            raise ValueError("Time must advance.")
        # Mode dwell time is in seconds, so skipped frames and different
        # frame rates have consistent transition probabilities.
        persistence = math.exp(-6. * dt / self._fps)
        switch = persistence * np.eye(2) + (1. - persistence) * self._stationary
        joint = self._weights[:, None] * switch
        self._weights = joint.sum(axis=0)
        mixing = joint / self._weights
        means = mixing.T @ self._states
        # Moment-match each target mode before propagating either of them.
        delta = self._states[:, None, :] - means
        spread = delta[..., :, None] * delta[..., None, :]
        cov = (mixing[..., None, None] * (self._cov[:, None] + spread)).sum(axis=0)
        transition = np.eye(4)
        transition[0, 2] = transition[1, 3] = dt
        noise = np.kron([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], np.eye(2))
        self._states = means @ transition.T
        self._cov = transition @ cov @ transition.T + np.stack([q * noise for q in self._q])
        return self.position

    def correct(self, point: Point) -> Point:
        log_weights = np.log(self._weights)
        for i, cov in enumerate(self._cov):
            innovation = point - self._states[i, :2]
            s = cov[:2, :2] + self._r
            # Both models see a two-dimensional measurement. The common
            # normalizing constant cancels when we normalize the posterior.
            log_weights[i] -= .5 * (np.linalg.slogdet(s)[1] +
                                     innovation @ np.linalg.solve(s, innovation))
            gain = np.linalg.solve(s, cov[:2]).T
            self._states[i] += gain @ innovation
            # Joseph form prevents catastrophic cancellation after long gaps.
            residual = np.eye(4)
            residual[:, :2] -= gain
            self._cov[i] = residual @ cov @ residual.T + gain @ self._r @ gain.T
        weights = np.exp(np.maximum(log_weights - log_weights.max(), -700.))
        self._weights = weights / weights.sum()
        return self.position


@dataclass
class _Look:
    # A square-root histogram for rotation-invariant colour and a small
    # spatial template for distinguishing cars with similar paint.
    hist: np.ndarray
    pattern: np.ndarray

    def similarity(self, other: _Look) -> float:
        colour = min(1., float(self.hist @ other.hist))
        # Compare both directions of travel and both axes of the track.
        errors = np.abs(self.pattern - other.pattern[0]).mean(axis=(1, 2, 3))
        return .68 * colour + .32 * max(0., 1. - 2. * float(errors.min()))

    def learn(self, other: _Look):
        self.hist = .91 * self.hist + .09 * other.hist
        self.hist /= np.linalg.norm(self.hist)
        errors = np.abs(other.pattern - self.pattern[0]).mean(axis=(1, 2, 3))
        aligned = np.roll(other.pattern, -int(errors.argmin()), axis=0)
        self.pattern = .91 * self.pattern + .09 * aligned


@dataclass
class _Detection:
    point: Point
    bbox: BBox
    look: _Look
    area: int
    score: float
    bright: bool = False


def _describe(image, background, point, box, motion, bright=False) -> _Detection:
    x, y, w, h = box
    roi = np.s_[max(0, int(y)):math.ceil(y+h), max(0, int(x)):math.ceil(x+w)]
    patch = image[roi]
    diff = cv2.absdiff(patch, background[roi]).max(axis=2)
    mask = diff >= 16
    area = int(mask.sum())
    fill = area / mask.size
    contrast = float(diff[mask].mean()) if area else 0.
    # CSRT-only proposals lack corroboration and enter the second pass.
    score = (.28 if motion else .10) + .32 * min(1., 2 * fill) + .30 * min(1., contrast / 80.)
    if not motion:
        score = min(score, .57)
    if bright:
        # MotionLock validates small, bright, achromatic foregrounds using
        # two time scales. Ignore dark rails in a loose user selection.
        white = (patch.min(axis=2) >= 88) & (np.ptp(patch, axis=2) <= 58)
        if (mask & white).sum() >= 5:
            mask &= white
            area = int(mask.sum())
        score = .98
    if area < max(4, mask.size * .04):
        mask[:] = True  # parked in the reference image
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[mask]
    hue, sat, val = hsv.T.astype(np.float32)
    # Circular hue and a separate value axis for silver, white and black cars.
    chromatic = sat >= 55
    bins = np.where(chromatic, hue / 10., 18. + val / 43.)
    left = bins.astype(int)
    right = np.where(chromatic, (left + 1) % 18, np.minimum(23, left + 1))
    frac = bins - left
    hist = np.bincount(left, weights=1. - frac, minlength=24)
    hist += np.bincount(right, weights=frac, minlength=24)
    pixels = patch.copy()
    pixels[~mask] = 0
    tile = cv2.resize(pixels, (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    look = _Look(np.sqrt(hist / hist.sum()), np.stack([np.rot90(tile, i) for i in range(4)]))
    return _Detection(point, box, look, area, score, bright)


def _same_box(a: _Detection, b: _Detection) -> bool:
    x, y, w, h = a.bbox
    u, v, r, s = b.bbox
    overlap = max(0., min(x+w, u+r) - max(x, u)) * max(0., min(y+h, v+s) - max(y, v))
    # A loose CSRT box and a tight foreground component may have low IoU.
    return (overlap > .58 * min(w*h, r*s) or
            math.dist(a.point, b.point) < .32 * min(max(w, h), max(r, s)))


def _assign(cost: np.ndarray, limit: float) -> list[tuple[int, int]]:
    """Minimum total cost with explicit misses and abstention on near-ties."""
    n, m = cost.shape
    if not n or not m:
        return []
    augmented = np.full((n, m+n), limit, dtype=float)
    augmented[:, :m] = np.where(np.isfinite(cost), cost, 1e6)
    pairs = _hungarian(augmented)
    total = sum(augmented[pair] for pair in pairs)
    chosen = []
    for row, col in pairs:
        if col >= m or cost[row, col] >= limit:
            continue
        # Compare the best *global* alternative to this particular assignment.
        # A merged car or an equal-cost swap cannot establish either identity.
        if (cost[:, col] < limit).sum() > 1 or (cost[row] < limit).sum() > 1:
            augmented[row, col] = 1e6
            alternative = sum(augmented[pair] for pair in _hungarian(augmented))
            augmented[row, col] = cost[row, col]
            if alternative - total < .055:
                continue
        chosen.append((row, col))
    return chosen


class _Car:
    def __init__(self, image, box, background, fps):
        self.background = background
        self.fps = fps
        self.local = MotionLock.try_create(image, box, background, fps)
        self.offset = 0
        if self.local is None:
            self.seed_tracker(image, box, 0)
        first = self.local.initial_sample
        reference = _describe(image, background, first.point, first.bbox, False,
                              isinstance(self.local, MotionLock))
        self.initial = reference.look
        self.online = _Look(reference.look.hist.copy(), reference.look.pattern.copy())
        self.parked = reference.area < .04 * box[2] * box[3]
        self.area = max(reference.area, .16 * box[2] * box[3])
        self.box = first.bbox
        self.size = max(box[2:])
        self.last = first.point
        self.last_t = 0
        self.motion = MotionIMM(first.point, self.size, fps)
        self.pending = None

    def seed_tracker(self, image, box, t):
        if isinstance(self.local, MotionLock):
            replacement = MotionLock.try_create(image, box, self.background, self.fps)
            if replacement is not None:
                self.local = replacement
                self.offset = t
            return
        self.offset = t
        # One shared global detector handles lost cars, never one per CSRT.
        self.local = HybridSingleObjectTracker(
            image, box, self.background, reacquire_delay=2**31-1
        )

    def project(self, dt, t):
        self.motion.predict(dt)
        gap = t - self.last_t
        speed = math.hypot(*self.motion.velocity)
        scale = max(1., self.background.shape[1] / 1280.)
        base = max(15. * scale, self.size, speed * .9)
        self.center = self.motion.position
        # After a long absence the last heading is no longer trustworthy.
        if gap > max(6, int(self.fps * .35)):
            self.center = self.last
        self.gate = min(1.8 * base * gap, max(base, 4 * self.motion.uncertainty,
                                              base * (1. + .4 * (gap - 1))),
                        240. * scale)
        # A global search after leaving the frame can find several other
        # bright cars. Restrict each search to physically plausible returns
        # before the local lock chooses a candidate and updates its history.
        h, w = self.background.shape[:2]
        x, y = self.last
        self.return_radius = None
        if (isinstance(self.local, MotionLock) and 3 <= gap < self.fps
                and min(x, w-x, y, h-y) < max(self.size, .035*w)):
            self.return_radius = self.size + gap * 1.25 * max(20. * scale, speed)

    def propose(self, image, t, allowed):
        def in_reach(point):
            return ((self.return_radius is None or math.dist(point, self.last) <= self.return_radius)
                    and (allowed is None or allowed(point)))

        return self.local.update(image, t-self.offset, allowed=in_reach)

    def cost(self, box: _Detection, t: int, strong: bool) -> float:
        gap = t - self.last_t
        gate = self.gate
        light = isinstance(self.local, MotionLock)
        if light and box.bright and gap > max(5, self.fps * .2):
            # The car can pass outside the camera and re-enter elsewhere.
            gate = max(gate, .65 * self.background.shape[1])
        if self.return_radius is not None and math.dist(self.last, box.point) > self.return_radius:
            return math.inf
        distance = math.dist(box.point, self.center) / gate
        if distance > 1.:
            return math.inf
        size_ratio = max(box.bbox[2:]) / self.size
        if not .24 <= size_ratio <= (3.5 if box.bright else 2.0):
            return math.inf
        appearance = .55 * self.initial.similarity(box.look) + .45 * self.online.similarity(box.look)
        if light and box.bright:
            # Auto-exposure and motion blur change the value histogram of
            # a white car. Keep its two-frame motion cue in the score.
            appearance = .68 + .32 * appearance
        elif light and (appearance < .79 or distance > .65):
            return math.inf
        if appearance < (.68 if gap > 2 else .49 if strong else .62):
            return math.inf
        if not box.bright and box.area < max(5, .13 * self.area) and not (self.parked and appearance > .82):
            return math.inf
        return (.73 * distance + 1.25 * (1. - appearance)
                + .17 * abs(math.log(size_ratio)) + .16 * (1. - box.score))

    def accept(self, image, t, detection, local, strong):
        gap = t - self.last_t
        point = detection.point
        # Require a second consistent high-confidence hit on long re-entries.
        if gap > max(5, self.fps * .2):
            prev, self.pending = self.pending, (t, point)
            if not prev or prev[0] != t - 1 or math.dist(prev[1], point) > max(2.2*self.size, 64.):
                return HybridTrackSample(t, point, detection.bbox, "candidate")
            self.motion = MotionIMM(prev[1], self.size, self.fps)
            self.motion.predict()
        self.pending = None
        self.motion.correct(point)
        self.last, self.last_t, self.box = point, t, detection.bbox
        if strong and gap == 1 and .45 < detection.area/self.area < 1.8:
            self.size = .82*self.size + .18*max(self.box[2:])
            self.area = .82*self.area + .18*detection.area
            if self.initial.similarity(detection.look) > .77:
                self.online.learn(detection.look)
        if not local.observed or math.dist(point, local.point) > self.size * .5:
            self.seed_tracker(image, self.box, t)
        return HybridTrackSample(t, point, self.box, "tracked" if gap == 1 else "reacquired")

    def miss(self, t):
        self.pending = None
        h, w = self.background.shape[:2]
        x, y = self.center
        point = max(0., min(x, w-1.)), max(0., min(y, h-1.))
        bw, bh = self.box[2:]
        box = (max(0., min(w-bw, x-bw/2)), max(0., min(h-bh, y-bh/2)), bw, bh)
        state = "predicted" if t - self.last_t <= 5 else "lost"
        return HybridTrackSample(t, point, box, state)


class JointTracker:
    """Preserve selection order and assign each visible object at most once."""
    def __init__(self, first_frame, boxes, background, fps):
        self.cars = [_Car(first_frame, box, background, fps) for box in boxes]
        self.initial_samples = [car.local.initial_sample for car in self.cars]
        self.detector = BackgroundMotionDetector(background, threshold=26, min_area=10,
                                                 max_area=int(max(5000, 4*max(c.area for c in self.cars))))
        self.t = 0
        self.high_matches = 0
        self.low_matches = 0

    def _detections(self, frame, local, allowed):
        proposals = []
        for car, sample in zip(self.cars, local):
            if not sample.observed or (allowed is not None and not allowed(sample.point)):
                continue
            x, y = sample.point
            if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                proposals.append(_describe(frame, self.detector.background, sample.point, sample.bbox,
                                           False, isinstance(car.local, MotionLock)))
        if (len(proposals) == len(self.cars) and all(d.bright for d in proposals)
                and not any(_same_box(d, e) for i, d in enumerate(proposals) for e in proposals[:i])):
            return proposals
        for obj in self.detector.detect(frame):
            point = obj.point
            nearby = [car for car in self.cars if math.dist(point, car.center) <= car.gate]
            if not any(.32 <= max(obj.bbox[2:]) / car.size <= 2.3 and
                       .12 * car.area <= obj.area <= 3.5 * car.area for car in nearby):
                continue
            # A merged foreground region cannot describe either car's centre.
            x, y, w, h = obj.bbox
            inside = [car for car in nearby if x <= car.center[0] <= x+w and y <= car.center[1] <= y+h]
            if len(inside) > 1 and obj.area > 1.4 * max(c.area for c in inside):
                continue
            if allowed is None or allowed(point):
                proposals.append(_describe(frame, self.detector.background, point, obj.bbox, True))
        # Suppress duplicates across *both* confidence tiers before association.
        boxes = []
        for box in sorted(proposals, key=lambda obj: -obj.score):
            if not any(_same_box(box, other) for other in boxes):
                boxes.append(box)
        return boxes

    def update(self, image, t, *, allowed=None) -> list[HybridTrackSample]:
        if t <= self.t:
            raise ValueError("Frame indices must increase.")
        local = []
        for car in self.cars:
            car.project(t-self.t, t)
            local.append(car.propose(image, t, allowed))
        self.t = t
        detections = self._detections(image, local, allowed)
        output = [None] * len(self.cars)
        for strong in (True, False):
            ids = [i for i, car in enumerate(self.cars)
                   if output[i] is None and (strong or t - car.last_t == 1)]
            boxes = [d for d in detections if (d.score >= .60) == strong]
            if not ids or not boxes:
                continue
            cost = np.array([[self.cars[i].cost(d, t, strong) for d in boxes] for i in ids])
            for row, col in _assign(cost, 1.04 if strong else .82):
                i = ids[row]
                output[i] = self.cars[i].accept(image, t, boxes[col], local[i], strong)
                if strong:
                    self.high_matches += 1
                else:
                    self.low_matches += 1
        return [sample or car.miss(t) for car, sample in zip(self.cars, output)]
