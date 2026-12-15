"""Fast selected-object tracking with occlusion recovery.

CSRT handles ordinary frame-to-frame motion at native image resolution.  When
it reports failure or becomes inconsistent with recent motion, a per-recording
background model proposes moving regions and a colour descriptor reacquires the
selected target.  The tracker deliberately emits predicted samples while the
target is hidden instead of silently attaching to an occluder.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional, Sequence

import cv2
import numpy as np


BBox = tuple[float, float, float, float]
Point = tuple[float, float]


@dataclass(frozen=True)
class MotionCandidate:
    point: Point
    bbox: BBox
    area: float
    appearance: np.ndarray


@dataclass(frozen=True)
class HybridTrackSample:
    frame_idx: int
    point: Point
    bbox: BBox
    state: str

    @property
    def observed(self) -> bool:
        return self.state in {"initialized", "tracked", "reacquired"}


def _appearance_bins(frame: np.ndarray) -> np.ndarray:
    """Quantize colour while making hue irrelevant for grey/white objects."""

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].copy()
    saturation = hsv[:, :, 1]
    hue[saturation < 60] = 0
    return np.clip(hue // 15, 0, 11) * 8 + np.clip(saturation // 32, 0, 7)


def _appearance_descriptor(bins: np.ndarray, mask: np.ndarray) -> np.ndarray:
    histogram = np.bincount(bins[mask], minlength=96).astype(np.float64)
    norm = float(np.linalg.norm(histogram))
    return histogram / norm if norm > 1e-12 else histogram


def target_appearance(
    frame: np.ndarray,
    background: np.ndarray,
    bbox: Sequence[float],
    difference_threshold: int = 25,
) -> np.ndarray:
    """Build the selected car's colour descriptor from its initial box."""

    x, y, width, height = map(int, bbox)
    x = max(0, x)
    y = max(0, y)
    right = min(frame.shape[1], x + max(1, width))
    bottom = min(frame.shape[0], y + max(1, height))
    if right <= x or bottom <= y:
        raise ValueError("Initial bounding box is outside the frame")

    delta = cv2.cvtColor(cv2.absdiff(frame, background), cv2.COLOR_BGR2GRAY)
    mask = np.zeros(delta.shape, dtype=bool)
    mask[y:bottom, x:right] = delta[y:bottom, x:right] > difference_threshold
    if not np.any(mask):
        mask[y:bottom, x:right] = True
    return _appearance_descriptor(_appearance_bins(frame), mask)


class BackgroundMotionDetector:
    """Find moving components against a background built for this recording."""

    def __init__(
        self,
        background: np.ndarray,
        threshold: int = 35,
        min_area: int = 20,
        max_area: int = 5000,
    ) -> None:
        self.background = background
        self.threshold = threshold
        self.min_area = min_area
        self.max_area = max_area
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def detect(self, frame: np.ndarray) -> list[MotionCandidate]:
        delta = cv2.cvtColor(
            cv2.absdiff(frame, self.background), cv2.COLOR_BGR2GRAY
        )
        mask = cv2.threshold(delta, self.threshold, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=2)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        bins = _appearance_bins(frame)

        candidates: list[MotionCandidate] = []
        for label in range(1, count):
            x, y, component_width, component_height, area = stats[label]
            if not self.min_area <= area <= self.max_area:
                continue
            if component_width < 3 or component_height < 3:
                continue
            component_mask = (
                labels[y : y + component_height, x : x + component_width] == label
            )
            appearance = _appearance_descriptor(
                bins[y : y + component_height, x : x + component_width],
                component_mask,
            )
            candidates.append(
                MotionCandidate(
                    point=(float(centers[label][0]), float(centers[label][1])),
                    bbox=(
                        float(x),
                        float(y),
                        float(component_width),
                        float(component_height),
                    ),
                    area=float(area),
                    appearance=appearance,
                )
            )
        return candidates


def select_reacquisition_candidate(
    candidates: Sequence[MotionCandidate],
    predicted: Point,
    velocity: Point,
    radius: float,
    appearance: np.ndarray,
) -> Optional[MotionCandidate]:
    """Choose a candidate using motion direction and selected-target colour."""

    speed = math.hypot(*velocity)
    best: Optional[MotionCandidate] = None
    best_score = math.inf
    for candidate in candidates:
        dx = candidate.point[0] - predicted[0]
        dy = candidate.point[1] - predicted[1]
        distance = math.hypot(dx, dy)
        if distance > radius:
            continue

        similarity = float(np.clip(np.dot(appearance, candidate.appearance), 0.0, 1.0))
        area_bonus = min(10.0, 0.02 * candidate.area)
        if speed > 2.0:
            ux, uy = velocity[0] / speed, velocity[1] / speed
            along = dx * ux + dy * uy
            perpendicular = abs(dx * uy - dy * ux)
            if (
                along < -radius * 0.6
                or perpendicular > radius * 0.85
                or (along < -5.0 and similarity < 0.95)
            ):
                continue
            score = (
                perpendicular
                + 0.15 * abs(along)
                - area_bonus
                + 80.0 * (1.0 - similarity)
            )
        else:
            score = distance - area_bonus + 80.0 * (1.0 - similarity)
        if score < best_score:
            best = candidate
            best_score = score
    return best


class HybridSingleObjectTracker:
    """Track one user-selected car and recover after short occlusions."""

    def __init__(
        self,
        first_frame: np.ndarray,
        bbox: Sequence[float],
        background: np.ndarray,
        *,
        reacquire_delay: int = 3,
        tracker_factory: Optional[Callable[[], object]] = None,
    ) -> None:
        if reacquire_delay < 1:
            raise ValueError("reacquire_delay must be at least one frame")
        if tracker_factory is None:
            if not hasattr(cv2, "TrackerCSRT_create"):
                raise RuntimeError(
                    "CSRT requires opencv-contrib-python; install the project requirements"
                )
            tracker_factory = cv2.TrackerCSRT_create

        self._tracker_factory = tracker_factory
        self._detector = BackgroundMotionDetector(background)
        self._appearance = target_appearance(first_frame, background, bbox)
        self._reacquire_delay = reacquire_delay
        self._bbox = tuple(float(value) for value in bbox)
        self._tracker = self._new_tracker(first_frame, self._bbox)
        x, y, width, height = self._bbox
        point = (x + width / 2.0, y + height / 2.0)
        self._history: list[tuple[int, float, float]] = [(0, *point)]
        self._frame_idx = 0
        self._lost_since: Optional[int] = None
        self._pending_reacquisition: Optional[tuple[int, Point, BBox, int]] = None
        self.reacquisition_attempt_frames: list[int] = []

    @property
    def initial_sample(self) -> HybridTrackSample:
        x, y, width, height = self._bbox
        return HybridTrackSample(
            0,
            (x + width / 2.0, y + height / 2.0),
            self._bbox,
            "initialized",
        )

    def _new_tracker(self, frame: np.ndarray, bbox: BBox) -> object:
        tracker = self._tracker_factory()
        tracker.init(frame, tuple(int(round(value)) for value in bbox))
        return tracker

    def _predict(self, frame_idx: int) -> tuple[Point, Point]:
        recent = self._history[-5:]
        velocities = []
        for first, second in zip(recent, recent[1:]):
            dt = second[0] - first[0]
            if dt:
                velocities.append(
                    ((second[1] - first[1]) / dt, (second[2] - first[2]) / dt)
                )
        if velocities:
            vx = float(np.median([item[0] for item in velocities]))
            vy = float(np.median([item[1] for item in velocities]))
        else:
            vx = vy = 0.0
        last_frame, last_x, last_y = self._history[-1]
        # Bound drift when an occlusion lasts longer than a short manoeuvre.
        dt = min(5, frame_idx - last_frame)
        return (last_x + vx * dt, last_y + vy * dt), (vx, vy)

    def update(self, frame: np.ndarray, frame_idx: int, *, allowed=None) -> HybridTrackSample:
        if frame_idx <= self._frame_idx:
            raise ValueError("frame_idx must increase on every update")
        self._frame_idx = frame_idx

        predicted, velocity = self._predict(frame_idx)
        if self._lost_since is None:
            ok, box = self._tracker.update(frame)
            if ok:
                x, y, width, height = map(float, box)
                point = (x + width / 2.0, y + height / 2.0)
                expected_speed = math.hypot(*velocity)
                if self._pending_reacquisition is not None:
                    pending_frame, pending_point, _, _ = self._pending_reacquisition
                    measured_speed = math.dist(point, pending_point) / max(
                        1, frame_idx - pending_frame
                    )
                    plausible_motion = (
                        expected_speed <= 5.0
                        or measured_speed >= expected_speed * 0.25
                    )
                    accepted = plausible_motion and math.dist(point, pending_point) <= 100.0
                else:
                    last_point = (self._history[-1][1], self._history[-1][2])
                    measured_speed = math.dist(point, last_point)
                    residual_limit = 20.0 if expected_speed > 5.0 else 35.0
                    plausible_motion = (
                        expected_speed <= 5.0
                        or measured_speed >= expected_speed * 0.25
                    )
                    accepted = (
                        plausible_motion and math.dist(point, predicted) <= residual_limit
                    )
                if accepted and (allowed is None or allowed(point)):
                    if self._pending_reacquisition is not None:
                        pending_frame, pending_point, _, _ = self._pending_reacquisition
                        self._history.append((pending_frame, *pending_point))
                    self._bbox = (x, y, width, height)
                    self._history.append((frame_idx, *point))
                    self._pending_reacquisition = None
                    return HybridTrackSample(frame_idx, point, self._bbox, "tracked")
            if self._pending_reacquisition is not None:
                self._lost_since = self._pending_reacquisition[3]
                self._pending_reacquisition = None
            else:
                self._lost_since = frame_idx

        predicted, velocity = self._predict(frame_idx)
        lost_frames = frame_idx - self._lost_since + 1
        if lost_frames > self._reacquire_delay:
            radius = min(220.0, 60.0 + 15.0 * lost_frames)
            # Build complete components before spatial gating.  Cropping at the
            # search boundary can split a car merged with a foreground rail and
            # move its centroid enough to select the rail instead.
            candidates = self._detector.detect(frame)
            if allowed is not None:
                candidates = [c for c in candidates if allowed(c.point)]
            candidate = select_reacquisition_candidate(
                candidates, predicted, velocity, radius, self._appearance
            )
            if candidate is not None:
                _, _, width, height = self._bbox
                x = min(max(0.0, candidate.point[0] - width / 2.0), frame.shape[1] - width)
                y = min(max(0.0, candidate.point[1] - height / 2.0), frame.shape[0] - height)
                self._bbox = (x, y, width, height)
                self._tracker = self._new_tracker(frame, self._bbox)
                self._pending_reacquisition = (
                    frame_idx,
                    candidate.point,
                    self._bbox,
                    self._lost_since,
                )
                self._lost_since = None
                self.reacquisition_attempt_frames.append(frame_idx)
                return HybridTrackSample(
                    frame_idx, candidate.point, self._bbox, "candidate"
                )

        _, _, width, height = self._bbox
        if lost_frames > 5:
            return HybridTrackSample(frame_idx, predicted, self._bbox, "lost")
        predicted_box = (
            predicted[0] - width / 2.0,
            predicted[1] - height / 2.0,
            width,
            height,
        )
        return HybridTrackSample(frame_idx, predicted, predicted_box, "predicted")
