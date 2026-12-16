"""Activity ownership and source clocks, independent of storage and capture."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date
from math import isfinite

from .race import Lap


def _required(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} is required.")


def _unique(values: Iterable[str | int], field: str) -> None:
    seen = set()
    for value in values:
        if value in seen:
            raise ValueError(f"Duplicate {field}.")
        seen.add(value)


@dataclass(frozen=True, slots=True)
class Event:
    """An optional grouping shared by activities."""

    id: str
    name: str

    def __post_init__(self) -> None:
        _required(self.id, "Event ID")
        _required(self.name, "Event name")


@dataclass(frozen=True, slots=True)
class SourceLink:
    """Bounds include both endpoints in the original recording clock."""

    id: str
    asset_id: str
    kind: str = "video"
    start_frame: int | None = None
    end_frame: int | None = None
    offset_s: float | None = None

    def __post_init__(self) -> None:
        _required(self.id, "Source link ID")
        _required(self.asset_id, "Asset ID")
        if self.kind not in ("video", "timing", "telemetry"):
            raise ValueError("Unknown source kind.")
        for frame in (self.start_frame, self.end_frame):
            if frame is None:
                continue
            if self.kind != "video" or type(frame) is not int or frame < 0:
                raise ValueError("Frame bounds require nonnegative video frame numbers.")
        if self.start_frame is not None and self.end_frame is not None and self.start_frame > self.end_frame:
            raise ValueError("The source interval ends before it starts.")
        if self.offset_s is not None and (
            type(self.offset_s) not in (float, int) or not isfinite(self.offset_s)
        ):
            raise ValueError("The clock offset must be finite.")

    def contains_frame(self, frame: int) -> bool:
        return (
            self.kind == "video"
            and frame >= (self.start_frame or 0)
            and (self.end_frame is None or frame <= self.end_frame)
        )

    def run_time_s(self, source_time_s: float) -> float | None:
        """An unknown offset leaves the source unsynchronized."""
        return None if self.offset_s is None else source_time_s + self.offset_s


@dataclass(frozen=True, slots=True)
class Participant:
    """One selected timing result for this entry in a Run."""

    id: str
    name: str
    laps: tuple[Lap, ...] = ()

    def __post_init__(self) -> None:
        _required(self.id, "Participant ID")
        _unique((lap.number for lap in self.laps), "lap number for this participant")


@dataclass(frozen=True, slots=True)
class Run:
    id: str
    name: str
    notes: str = ""
    sources: tuple[SourceLink, ...] = ()
    participants: tuple[Participant, ...] = ()

    def __post_init__(self) -> None:
        _required(self.id, "Run ID")
        _required(self.name, "Run name")
        _unique((source.id for source in self.sources), "source link ID")
        _unique((entry.id for entry in self.participants), "participant ID")

    def link_source(self, source: SourceLink) -> Run:
        return replace(self, sources=(*self.sources, source))

    @property
    def lap_count(self) -> int:
        return sum(len(entry.laps) for entry in self.participants)


@dataclass(frozen=True, slots=True)
class ActivitySession:
    """One visit with a local activity date and an explicit Run order."""

    id: str
    name: str
    date: date
    kind: str = "practice"
    event_id: str | None = None
    track_name: str = ""
    notes: str = ""
    runs: tuple[Run, ...] = ()
    track_revision_id: str | None = None

    def __post_init__(self) -> None:
        _required(self.id, "Session ID")
        _required(self.name, "Session name")
        if type(self.date) is not date:
            raise ValueError("A session requires a local date.")
        if self.kind not in ("practice", "testing", "qualifying", "race"):
            raise ValueError("Unknown session kind.")
        if self.event_id is not None:
            _required(self.event_id, "Event ID")
        if self.track_revision_id is not None:
            _required(self.track_revision_id, "Track revision ID")
        _unique((run.id for run in self.runs), "Run ID")
        _unique((s.id for run in self.runs for s in run.sources), "source link ID in this Session")

    def next_run_name(self) -> str:
        number = len(self.runs) + 1
        taken = {run.name.strip().casefold() for run in self.runs}
        while f"run {number}" in taken:
            number += 1
        return f"Run {number}"

    def add_run(self, run: Run) -> ActivitySession:
        return replace(self, runs=(*self.runs, run))

    def reorder_runs(self, ids: Iterable[str]) -> ActivitySession:
        order = tuple(ids)
        by_id = {run.id: run for run in self.runs}
        if len(order) != len(by_id) or set(order) != by_id.keys():
            raise ValueError("Include each Run exactly once.")
        return replace(self, runs=tuple(by_id[key] for key in order))

    def link_source(self, run_id: str, source: SourceLink) -> ActivitySession:
        for i, run in enumerate(self.runs):
            if run.id == run_id:
                linked = run.link_source(source)
                return replace(self, runs=(*self.runs[:i], linked, *self.runs[i + 1:]))
        raise ValueError("Unknown Run ID.")

    @property
    def lap_count(self) -> int:
        return sum(run.lap_count for run in self.runs)
