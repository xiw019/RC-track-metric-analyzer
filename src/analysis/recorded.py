"""Project measured results without recomputing or rewriting their original data."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

from ..domain.race import DistanceTrace, Evidence, Lap, MeasuredReport, Telemetry, Track, Vehicle


@dataclass(frozen=True, init=False)
class RecordedAnalysis:
    """Keep the wire format intact. Build the domain view only for analysis consumers."""

    payload: dict
    report_id: str | None

    def __init__(self, payload: dict, report_id: str | None = None, *, session_id: str | None = None):
        if session_id is not None and report_id is not None and report_id != session_id:
            raise ValueError('Conflicting report_id and session_id.')
        object.__setattr__(self, 'payload', payload)
        object.__setattr__(self, 'report_id', report_id if report_id is not None else session_id)

    @cached_property
    def report(self) -> MeasuredReport:
        return recorded_report(self.payload, report_id=self.report_id)

    # Legacy script names share the same key and lazy projection.
    @property
    def session_id(self) -> str | None:
        return self.report_id

    @property
    def session(self) -> MeasuredReport:
        return self.report

    def vehicle_rows(self) -> Iterator[tuple[Vehicle, list[dict]]]:
        """Pair each vehicle with its original rows, including pixel and recovery data."""
        for vehicle, source in zip(self.report.vehicles, self.payload['cars'], strict=True):
            yield vehicle, source['samples']


def _evidence(row: dict) -> Evidence:
    state = row.get('state')
    if not row['observed']:
        if state == 'candidate':
            return 'candidate'
        return 'missing' if state == 'lost' else 'predicted'
    if state in ('rf-confirmed', 'bidirectional', 'reacquired'):
        return 'recovered'
    return 'corrected' if state == 'corrected' else 'observed'


@dataclass(frozen=True, slots=True)
class _RecordedSamples:
    """Iterate on demand. Reading a summary must never expand a recording into frame objects."""

    rows: list[dict]
    fps: float

    def __iter__(self) -> Iterator[Telemetry]:
        for row in self.rows:
            world = row.get('world')
            yield Telemetry(
                time_s=row['frame'] / self.fps,
                frame=row['frame'],
                evidence=_evidence(row),
                position_m=tuple(world) if row['observed'] and world is not None else None,
                speed_kmh=row.get('speed'),
                acceleration_m_s2=row.get('accel'),
                g_long=row.get('g_long'),
                g_lat=row.get('g_lat'),
                g_total=row.get('g_total'),
                turn_rate_dps=row.get('turn_rate_dps'),
                has_candidate=not row['observed'] and (
                    row.get('state') == 'candidate' or row.get('recovery') is not None
                ),
            )


def _lap(row: dict, traces: dict) -> Lap:
    trace = traces.get(str(row['lap_number']))
    return Lap(
        number=row['lap_number'],
        duration_s=row['lap_time'],
        start_s=row.get('start_time'),
        end_s=row.get('end_time'),
        start_frame=row.get('start_frame'),
        end_frame=row.get('end_frame'),
        has_gaps=row.get('has_gaps', False),
        missing_frames=row.get('missing_frames'),
        estimated=row.get('estimated', False),
        start_estimated=row.get('start_estimated'),
        end_estimated=row.get('end_estimated'),
        trace=DistanceTrace(trace.get('time'), trace.get('speed'), trace.get('sectors'))
        if trace is not None else None,
    )


def recorded_report(result: dict, *, report_id: str | None = None) -> MeasuredReport:
    """A source link or snapshot can identify the report independently of the recording."""
    video = result['video']
    chrono = result.get('chrono') or {}
    profiles = chrono.get('cars') or {}
    vehicles = []
    for index, car in enumerate(result['cars'], 1):
        # Match the positional key used by analyse_race for older recordings.
        car_id = car.get('id', index)
        traces = profiles.get(str(car_id), {}).get('laps') or {}
        vehicles.append(Vehicle(
            id=car_id,
            name=car.get('name', ''),
            laps=tuple(_lap(row, traces) for row in car['laps']),
            telemetry=_RecordedSamples(car['samples'], video['fps']),
        ))

    # The calibration and timing line use source pixels. The bird image has its own crop.
    line = result.get('calibration') or result.get('timing') or {}
    track = None
    if line or any(chrono.get(key) is not None for key in ('path', 'length', 'distance', 'sectors')):
        track = Track(
            reference_length_m=chrono.get('length'),
            reference_path_m=chrono.get('path'),
            distance_m=chrono.get('distance'),
            sector_boundaries_m=chrono.get('sectors'),
            finish_px=tuple((x, y) for x, y in line.get('finish', ())),
            finish_reference_frame=line.get('finish_reference'),
        )
    return MeasuredReport(
        id=report_id if report_id is not None else video['id'],
        recording_id=video.get('id'),
        fps=video['fps'],
        vehicles=tuple(vehicles),
        track=track,
    )


def recorded_session(result: dict, *, session_id: str | None = None) -> MeasuredReport:
    """Compatibility for scripts using the original adapter."""
    return recorded_report(result, report_id=session_id)
