"""Time finite gate crossings in image or ground space, marking estimates across tracking gaps."""

from bisect import bisect_left
from dataclasses import dataclass
import math
from typing import Dict, List, Tuple

import numpy as np

from ..domain.crossing import FinishLine, passage


@dataclass
class Lap:
    """One timed interval. Frame indices round up to the next video frame."""
    lap_number: int
    start_frame: int
    end_frame: int
    start_time: float       # interpolated seconds from video start
    end_time: float
    lap_time: float
    traj_start_idx: int     # into the original, unfiltered trajectory
    traj_end_idx: int
    has_gaps: bool = False
    missing_frames: int = 0
    estimated: bool = False
    start_estimated: bool = False
    end_estimated: bool = False


@dataclass(frozen=True)
class _Crossing:
    index: int
    frame: int
    at: float               # fractional frame at the line
    positive: bool
    missed: int             # cumulative missing frames before this crossing frame
    estimated: bool         # interpolated across one or more unobserved frames


class LapDetector:
    """Time consecutive passes in the same direction across a finite line."""

    def __init__(
        self,
        line_pt1: Tuple[float, float],
        line_pt2: Tuple[float, float],
    ):
        self.line_pt1 = np.array(line_pt1, dtype=np.float64)
        self.line_pt2 = np.array(line_pt2, dtype=np.float64)

    def _events(self, observations):
        """Yield crossings, with None marking any break in timing continuity.

        A missed stretch is a straight, constant-speed segment between two
        observations for lap timing only. It can yield at most one crossing.
        No extrapolation at either end, no shared segment across a manual reset,
        and no assumption that a car completed an invisible extra lap.
        """
        line = FinishLine(self.line_pt1.tolist(), self.line_pt2.tolist())
        previous = None
        prior_side = 0.
        missed = 0
        for index, frame, point, restart in observations:
            current = line.coordinates(point)
            if current is None or restart or (previous is not None and frame <= previous[1]):
                previous = None
                yield None
                if current is None:
                    continue
            if previous is None:
                prior_side = 0.
            else:
                prev_i, prev_frame, old = previous
                span = frame - prev_frame
                fraction, slide = passage(prior_side, old, current)
                if slide:
                    yield None
                elif fraction == 0:
                    yield _Crossing(prev_i, prev_frame, float(prev_frame), current[1] > 0, missed, False)
                elif fraction is not None:
                    at = prev_frame + fraction * span
                    crossing = max(prev_frame + 1, math.ceil(at - 1e-10))
                    before = missed + crossing - prev_frame - 1
                    yield _Crossing(index, crossing, at, current[1] > 0, before, span > 1)
                prior_side = old[1]
                missed += span - 1
            previous = index, frame, current

    def _time(self, observations, fps, min_frames):
        if not (math.isfinite(fps) and fps > 0):
            raise ValueError("Lap timing needs a positive frame rate.")
        laps = []
        start = None
        for end in self._events(observations):
            if (start is not None and end is not None and end.positive == start.positive
                    and end.at - start.at >= min_frames):
                # Count gaps on [start_frame, end_frame), matching the CSV.
                # A shared estimated boundary affects BOTH neighboring laps.
                missing = end.missed - start.missed
                estimated = start.estimated or end.estimated
                laps.append(Lap(
                    lap_number=len(laps) + 1,
                    start_frame=start.frame, end_frame=end.frame,
                    start_time=start.at / fps, end_time=end.at / fps,
                    lap_time=(end.at - start.at) / fps,
                    traj_start_idx=start.index, traj_end_idx=end.index,
                    has_gaps=missing > 0 or estimated, missing_frames=missing,
                    estimated=estimated, start_estimated=start.estimated,
                    end_estimated=end.estimated,
                ))
            start = end
        return laps

    def detect_session_laps(self, samples, video_fps: float, *, world: bool) -> List[Lap]:
        """Only measured positions can anchor a crossing or a timing estimate."""
        def observations():
            restart = False
            in_gap = False
            for i, row in enumerate(samples):
                state = row.get('state')
                measured = row['observed'] and (not world or row.get('world') is not None)
                # Re-selecting a missing car provides the far timing anchor.
                # A correction during uninterrupted tracking starts a new run.
                if state == 'initialized' or (state == 'corrected' and not (in_gap and measured)):
                    restart = True
                in_gap = not measured
                if in_gap:
                    continue
                point = row['world'] if world else (row['x'], row['y'])
                yield i, row['frame'], point, restart
                restart = False

        laps = self._time(observations(), video_fps, max(1., .5 * video_fps))
        # Interpolated events can occur before the next observed sample.
        for lap in laps:
            if lap.start_estimated:
                lap.traj_start_idx = bisect_left(samples, lap.start_frame, key=lambda r: r['frame'])
            if lap.end_estimated:
                lap.traj_end_idx = bisect_left(samples, lap.end_frame, key=lambda r: r['frame'])
        return laps

    def detect_crossings(
        self,
        trajectory: List[Tuple[int, float, float]],
    ) -> List[Tuple[int, int, float]]:
        """Return the original trajectory index, crossing frame and direction sign."""
        data = ((i, f, (x, y), False) for i, (f, x, y) in enumerate(trajectory))
        return [(c.index, c.frame, 1. if c.positive else -1.)
                for c in self._events(data) if c is not None]

    def detect_laps(
        self,
        trajectory: List[Tuple[int, float, float]],
        video_fps: float = 30.0,
        min_lap_frames: int = 30,
    ) -> List[Lap]:
        """Time a raw trajectory of (frame, x, y) observations."""
        data = ((i, f, (x, y), False) for i, (f, x, y) in enumerate(trajectory))
        return self._time(data, video_fps, min_lap_frames)

    # ── Formatting ───────────────────────────────────────────────────────

    @staticmethod
    def get_lap_summary(laps: List[Lap]) -> str:
        """Human-readable lap summary."""
        if not laps:
            return "No laps detected"

        best = min(laps, key=lambda l: l.lap_time)

        lines = [f"Laps detected: {len(laps)}", ""]
        for lap in laps:
            marker = "  (estimated)" if lap.estimated else ""
            if lap is best:
                marker += "  ★ BEST"
            lines.append(
                f"  Lap {lap.lap_number}: {lap.lap_time:.3f}s "
                f"(frames {lap.start_frame}–{lap.end_frame}){marker}"
            )

        suffix = " (estimated)" if best.estimated else ""
        lines.append(f"\nBest Lap: #{best.lap_number} — {best.lap_time:.3f}s{suffix}")

        if len(laps) > 1:
            avg = sum(l.lap_time for l in laps) / len(laps)
            lines.append(f"Average:  {avg:.3f}s")
            worst = max(laps, key=lambda l: l.lap_time)
            delta = worst.lap_time - best.lap_time
            lines.append(f"Spread:   {delta:.3f}s")

        return "\n".join(lines)
