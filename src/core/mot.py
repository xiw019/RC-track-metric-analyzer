"""Detector-agnostic multi-object association for RC-car experiments.

The tracker consumes point observations in any consistent coordinate system.
Image pixels work for early experiments; ground-plane metres are preferred once
a homography is available.  Appearance vectors are optional, which lets a
detector, colour histogram, ReID model, or fiducial marker share the same API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence
import math

import numpy as np


def _unit_vector(value: Optional[Sequence[float]]) -> Optional[np.ndarray]:
    if value is None:
        return None
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else None


@dataclass
class Detection:
    """One vehicle observation produced by any detector."""

    point: Sequence[float]
    confidence: float = 1.0
    bbox: Optional[tuple[float, float, float, float]] = None
    appearance: Optional[Sequence[float]] = None
    heading: Optional[float] = None
    source_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.point = np.asarray(self.point, dtype=np.float64).reshape(2)
        self.appearance = _unit_vector(self.appearance)


@dataclass(frozen=True)
class TrackSample:
    frame_idx: int
    x: float
    y: float
    observed: bool
    confidence: float


@dataclass(frozen=True)
class TrackView:
    track_id: int
    point: tuple[float, float]
    velocity: tuple[float, float]
    bbox: Optional[tuple[float, float, float, float]]
    heading: Optional[float]
    confidence: float
    hits: int
    missed: int
    confirmed: bool


@dataclass
class _Track:
    track_id: int
    position: np.ndarray
    state_frame: int
    bbox: Optional[tuple[float, float, float, float]] = None
    appearance: Optional[np.ndarray] = None
    heading: Optional[float] = None
    confidence: float = 1.0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    hits: int = 1
    missed: int = 0
    age: int = 1
    history: list[TrackSample] = field(default_factory=list)
    last_observed_frame: int = 0
    last_observed_position: np.ndarray = field(
        default_factory=lambda: np.zeros(2, dtype=np.float64)
    )

    def predict_to(self, frame_idx: int) -> int:
        dt = frame_idx - self.state_frame
        if dt < 0:
            raise ValueError("frame_idx must be monotonic")
        if dt:
            self.position = self.position + self.velocity * dt
            self.state_frame = frame_idx
            self.age += dt
        return dt

    def update(
        self,
        detection: Detection,
        frame_idx: int,
        velocity_momentum: float,
        appearance_momentum: float,
    ) -> None:
        observed_dt = max(1, frame_idx - self.last_observed_frame)
        measured_velocity = (
            detection.point - self.last_observed_position
        ) / observed_dt
        self.velocity = (
            velocity_momentum * self.velocity
            + (1.0 - velocity_momentum) * measured_velocity
        )
        self.position = detection.point.copy()
        self.bbox = detection.bbox
        self.heading = detection.heading
        self.confidence = float(detection.confidence)
        if detection.appearance is not None:
            if self.appearance is None:
                self.appearance = detection.appearance.copy()
            else:
                self.appearance = _unit_vector(
                    appearance_momentum * self.appearance
                    + (1.0 - appearance_momentum) * detection.appearance
                )
        self.last_observed_frame = frame_idx
        self.last_observed_position = detection.point.copy()
        self.hits += 1
        self.missed = 0
        self.history.append(
            TrackSample(
                frame_idx,
                float(self.position[0]),
                float(self.position[1]),
                True,
                self.confidence,
            )
        )

    def mark_missed(self, frame_idx: int, frame_gap: int) -> None:
        self.missed += max(1, frame_gap)
        self.history.append(
            TrackSample(
                frame_idx,
                float(self.position[0]),
                float(self.position[1]),
                False,
                0.0,
            )
        )


def _angle_distance(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi) / math.pi


def _hungarian(cost: np.ndarray) -> list[tuple[int, int]]:
    """Minimum-cost assignment for n rows and m columns where n <= m."""

    n, m = cost.shape
    if n == 0:
        return []
    if n > m:
        raise ValueError("Hungarian implementation requires rows <= columns")

    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int64)
    way = np.zeros(m + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                current = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if current < minv[j]:
                    minv[j] = current
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    return [(int(p[j] - 1), j - 1) for j in range(1, m + 1) if p[j] != 0]


class MultiObjectTracker:
    """Associate detections using motion, appearance, and heading cues."""

    def __init__(
        self,
        max_missed: int = 30,
        min_hits: int = 3,
        max_distance: float = 80.0,
        max_cost: float = 1.6,
        position_weight: float = 1.0,
        appearance_weight: float = 0.8,
        heading_weight: float = 0.2,
        velocity_momentum: float = 0.55,
        appearance_momentum: float = 0.9,
    ) -> None:
        if max_missed < 0 or min_hits < 1 or max_distance <= 0:
            raise ValueError("Invalid tracker configuration")
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.max_distance = max_distance
        self.max_cost = max_cost
        self.position_weight = position_weight
        self.appearance_weight = appearance_weight
        self.heading_weight = heading_weight
        self.velocity_momentum = velocity_momentum
        self.appearance_momentum = appearance_momentum
        self._tracks: dict[int, _Track] = {}
        self._finished: dict[int, _Track] = {}
        self._next_id = 1
        self._frame_idx: Optional[int] = None

    @property
    def all_tracks(self) -> dict[int, list[TrackSample]]:
        combined = {**self._finished, **self._tracks}
        return {track_id: list(track.history) for track_id, track in combined.items()}

    def _start_track(self, detection: Detection, frame_idx: int) -> None:
        track_id = self._next_id
        self._next_id += 1
        track = _Track(
            track_id=track_id,
            position=detection.point.copy(),
            state_frame=frame_idx,
            bbox=detection.bbox,
            appearance=(
                detection.appearance.copy()
                if detection.appearance is not None
                else None
            ),
            heading=detection.heading,
            confidence=float(detection.confidence),
            last_observed_frame=frame_idx,
            last_observed_position=detection.point.copy(),
        )
        track.history.append(
            TrackSample(
                frame_idx,
                float(detection.point[0]),
                float(detection.point[1]),
                True,
                float(detection.confidence),
            )
        )
        self._tracks[track_id] = track

    def _association_cost(self, track: _Track, detection: Detection) -> float:
        distance = float(np.linalg.norm(track.position - detection.point))
        speed = float(np.linalg.norm(track.velocity))
        gate = self.max_distance + speed * min(track.missed + 1, 6)
        if distance > gate:
            return np.inf

        cost = self.position_weight * distance / gate
        if track.appearance is not None and detection.appearance is not None:
            cosine = float(np.clip(np.dot(track.appearance, detection.appearance), -1, 1))
            cost += self.appearance_weight * (1.0 - cosine)
        if track.heading is not None and detection.heading is not None:
            cost += self.heading_weight * _angle_distance(track.heading, detection.heading)
        return cost

    def update(
        self,
        detections: Iterable[Detection],
        frame_idx: int,
    ) -> list[TrackView]:
        detections = list(detections)
        if self._frame_idx is not None and frame_idx <= self._frame_idx:
            raise ValueError("frame_idx must increase on every update")
        self._frame_idx = frame_idx

        track_ids = list(self._tracks)
        frame_gaps: dict[int, int] = {}
        for track_id in track_ids:
            frame_gaps[track_id] = self._tracks[track_id].predict_to(frame_idx)

        matches: list[tuple[int, int]] = []
        if track_ids and detections:
            raw = np.array(
                [
                    [self._association_cost(self._tracks[tid], det) for det in detections]
                    for tid in track_ids
                ],
                dtype=np.float64,
            )
            # One private dummy column per track allows tracks to remain unmatched.
            augmented = np.full(
                (len(track_ids), len(detections) + len(track_ids)),
                self.max_cost,
                dtype=np.float64,
            )
            augmented[:, : len(detections)] = np.where(
                np.isfinite(raw), raw, self.max_cost + 1e6
            )
            for row, column in _hungarian(augmented):
                if column < len(detections) and raw[row, column] < self.max_cost:
                    matches.append((row, column))

        matched_rows = {row for row, _ in matches}
        matched_detections = {column for _, column in matches}
        for row, column in matches:
            track = self._tracks[track_ids[row]]
            track.update(
                detections[column],
                frame_idx,
                self.velocity_momentum,
                self.appearance_momentum,
            )

        for row, track_id in enumerate(track_ids):
            if row not in matched_rows:
                self._tracks[track_id].mark_missed(
                    frame_idx, frame_gaps[track_id]
                )

        for column, detection in enumerate(detections):
            if column not in matched_detections:
                self._start_track(detection, frame_idx)

        for track_id in list(self._tracks):
            if self._tracks[track_id].missed > self.max_missed:
                self._finished[track_id] = self._tracks.pop(track_id)

        return self.views()

    def views(self, include_tentative: bool = True) -> list[TrackView]:
        result = []
        for track in self._tracks.values():
            confirmed = track.hits >= self.min_hits
            if not include_tentative and not confirmed:
                continue
            result.append(
                TrackView(
                    track_id=track.track_id,
                    point=(float(track.position[0]), float(track.position[1])),
                    velocity=(float(track.velocity[0]), float(track.velocity[1])),
                    bbox=track.bbox,
                    heading=track.heading,
                    confidence=track.confidence,
                    hits=track.hits,
                    missed=track.missed,
                    confirmed=confirmed,
                )
            )
        return sorted(result, key=lambda item: item.track_id)
