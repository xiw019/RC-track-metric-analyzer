"""Read models for measured reports. Times share the source time origin."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

Point = tuple[float, float]
Evidence = Literal["observed", "corrected", "recovered", "predicted", "candidate", "missing"]


@dataclass(frozen=True, slots=True)
class Telemetry:
    time_s: float
    evidence: Evidence
    frame: int | None = None
    position_m: Point | None = None
    speed_kmh: float | None = None
    acceleration_m_s2: float | None = None
    g_long: float | None = None
    g_lat: float | None = None
    g_total: float | None = None
    turn_rate_dps: float | None = None
    has_candidate: bool = False


@dataclass(frozen=True, slots=True)
class DistanceTrace:
    """Recorded channels are borrowed. An incomplete trace stays incomplete."""

    elapsed_s: Sequence[float] | None
    speed_kmh: Sequence[float] | None
    sectors_s: Sequence[float] | None


@dataclass(frozen=True, slots=True)
class Lap:
    """The number is local to the owning vehicle. Crossing times may be fractional."""

    number: int
    duration_s: float
    start_s: float | None = None
    end_s: float | None = None
    start_frame: int | None = None
    end_frame: int | None = None
    has_gaps: bool = False
    missing_frames: int | None = None
    estimated: bool = False
    start_estimated: bool | None = None
    end_estimated: bool | None = None
    trace: DistanceTrace | None = None


@dataclass(frozen=True, slots=True)
class Vehicle:
    id: int
    name: str
    laps: tuple[Lap, ...]
    telemetry: Iterable[Telemetry] = ()

    def laps_at_frames(self, frames: Iterable[int]) -> Iterator[Lap | None]:
        """Match ordered frames in one pass. A shared crossing starts the next lap."""
        laps = iter(self.laps)
        lap = next(laps, None)
        for frame in frames:
            while lap is not None:
                if lap.start_frame is not None and lap.end_frame is not None and frame < lap.end_frame:
                    break
                lap = next(laps, None)
            yield lap if lap and lap.start_frame is not None and frame >= lap.start_frame else None


@dataclass(frozen=True, slots=True)
class Track:
    reference_length_m: float | None = None
    reference_path_m: Sequence[Sequence[float]] | None = None
    distance_m: Sequence[float] | None = None
    sector_boundaries_m: Sequence[float] | None = None
    finish_px: tuple[Point, ...] = ()
    finish_reference_frame: int | None = None


@dataclass(frozen=True, slots=True)
class MeasuredReport:
    """Measurements for a single report, optionally tied to a source recording."""

    id: str
    vehicles: tuple[Vehicle, ...]
    track: Track | None = None
    recording_id: str | None = None
    fps: float | None = None

    @property
    def lap_count(self) -> int:
        return sum(len(vehicle.laps) for vehicle in self.vehicles)


# Compatibility for scripts written before reports and activity visits had distinct names.
Session = MeasuredReport
