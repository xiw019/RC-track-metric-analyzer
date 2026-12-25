"""One lap clock for a Live capture and for a recording.

The clock reads (time, point) observations of one car and a finite finish
line. A Live capture feeds it one observation per frame as the car runs.
A recording folds all of its samples through it at publication. The two
inputs differ only in the explicit Policy below.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import math
from typing import Any, List


class FinishLine:
    def __init__(self, a, b):
        self.a = a
        self.dx, self.dy = b[0] - a[0], b[1] - a[1]
        self.length = math.hypot(self.dx, self.dy)
        self.square = self.dx**2 + self.dy**2

    def coordinates(self, point):
        """Normalized position along the line and signed perpendicular offset."""
        x, y = point[0] - self.a[0], point[1] - self.a[1]
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(self.square) and self.square > 1e-16):
            return None
        u = (self.dx*x + self.dy*y) / self.square
        v = (self.dx*y - self.dy*x) / self.square
        return u, 0. if abs(v) < 1e-10 else v


def passage(prior_side, previous, current):
    """Return (crossing fraction or None, interrupted by sliding along the gate)."""
    pu, pv = previous
    u, v = current
    if pv * v < 0:
        fraction = pv / (pv - v)
        if -1e-10 <= pu + fraction * (u - pu) <= 1 + 1e-10:
            return fraction, False
    elif pv == 0:
        # A touch counts only after a measured point on the opposite side.
        if prior_side * v < 0 and -1e-10 <= pu <= 1 + 1e-10:
            return 0., False
        if v == 0 and max(pu, u) >= 0 and min(pu, u) <= 1:
            return None, True
    return None, False


@dataclass(frozen=True, slots=True)
class Policy:
    """What one input lets the clock assume. Times and distances are in the caller's units."""

    # Shortest lap.
    minimum: float
    # Longest step between two observations of continuous tracking.
    gap: float
    # True joins a longer step with a straight segment that may hold one estimated
    # crossing. False never times across it.
    bridge: bool
    # True times one direction, fixed by the first crossing, once per circuit: a
    # crossing counts after the car moved more than leave away from the line and
    # the minimum has passed, and any other crossing is ignored. False pairs each
    # crossing with the next one in the same direction, and every crossing restarts
    # the lap.
    lock: bool
    leave: float = 0.
    # A step longer than min(cap, base + rate * elapsed) belongs to another car.
    reach: tuple[float, float, float] | None = None


# Capture seconds and preview pixels. Detections can jump between cars, so a
# gap or an implausible step ends the lap in progress.
LIVE = Policy(minimum=1., gap=.4, bridge=False, lock=True, leave=45., reach=(25., 2600., 380.))


def recorded(fps):
    """Frames. A reviewed track keeps its identity through a gap, so the gap is joined."""
    return Policy(minimum=max(1., .5 * fps), gap=1., bridge=True, lock=False)


@dataclass(frozen=True, slots=True)
class Crossing:
    at: float                 # interpolated time at the line
    forward: bool = True
    estimated: bool = False   # interpolated across a joined gap
    missed: float = 0.        # time inside joined gaps before the step that crossed
    previous: float | None = None   # time of the observation before the line
    touched: bool = False     # that observation was on the line
    before: Any = None        # the caller's tags of the two observations around the line
    after: Any = None


@dataclass(frozen=True, slots=True)
class Passage:
    """One timed circuit. It ends at its second crossing."""

    start: Crossing
    end: Crossing

    @property
    def at(self):
        return self.end.at

    @property
    def started(self):
        return self.start.at

    @property
    def duration(self):
        return self.end.at - self.start.at

    @property
    def estimated(self):
        return self.start.estimated or self.end.estimated


class Clock:
    """Time passages of one car through a finite line."""

    def __init__(self, finish, policy: Policy):
        self.line = FinishLine(*finish)
        self.policy = policy
        self.previous = None
        self.prior_side = 0.
        self.start: Crossing | None = None
        self.direction = None
        self.away = False
        self.missed = 0.

    def _continuous(self, elapsed, old, point):
        policy = self.policy
        if elapsed <= 0 or (elapsed > policy.gap and not policy.bridge):
            return False
        if policy.reach:
            base, rate, cap = policy.reach
            return math.dist(old, point) <= min(cap, base + rate * elapsed)
        return True

    def observe(self, at, point, *, restart=False, tag=None) -> Passage | None:
        """Add one measured position. restart tells that it does not continue the previous one."""
        policy = self.policy
        current = self.line.coordinates(point)
        previous, self.previous = self.previous, (at, point, current, tag) if current else None
        if not current or not previous or restart or not self._continuous(at - previous[0], previous[1], point):
            self.start = None
            self.prior_side = 0.
            return None
        then, _, before, tag_before = previous
        elapsed = at - then
        if policy.lock and abs(current[1]) * self.line.length > policy.leave:
            self.away = True
        fraction, slide = passage(self.prior_side, before, current)
        self.prior_side = before[1]
        missed = self.missed
        self.missed += max(0., elapsed - policy.gap)
        if slide:
            self.start = None
        if fraction is None:
            return None
        crossing = Crossing(then + fraction * elapsed, current[1] > 0, fraction > 0 and elapsed > policy.gap,
                            missed, then, fraction == 0, tag_before, tag)
        start = self.start
        if policy.lock:
            if self.direction is not None and crossing.forward != self.direction:
                if self.away:
                    self.start = None
                return None
            if start is not None and (not self.away or crossing.at - start.at < policy.minimum):
                return None
            self.away = False
            self.direction = crossing.forward
            self.start = crossing
            return Passage(start, crossing) if start else None
        self.start = crossing
        if start and start.forward == crossing.forward and crossing.at - start.at >= policy.minimum:
            return Passage(start, crossing)
        return None


@dataclass
class Lap:
    """One timed interval of a recording. Frame indices round up to the next video frame."""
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


def _frame(crossing):
    """(sample index, frame, missing frames before it) of the first frame at or after the line."""
    if crossing.touched:
        return crossing.before, int(crossing.previous), int(crossing.missed)
    frame = max(int(crossing.previous) + 1, math.ceil(crossing.at - 1e-10))
    return crossing.after, frame, int(crossing.missed) + frame - int(crossing.previous) - 1


def session_laps(samples, fps, finish, *, world: bool, policy: Policy | None = None) -> List[Lap]:
    """Fold the samples of one recorded car through the clock.

    Only measured positions can anchor a crossing or a timing estimate. A missed
    stretch is a straight, constant-speed segment between two observations for lap
    timing only. It can yield at most one crossing. No extrapolation at either end,
    no shared segment across a manual reset, and no assumption that a car completed
    an invisible extra lap.
    """
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError("Lap timing needs a positive frame rate.")
    clock = Clock(finish, policy or recorded(fps))
    laps = []
    restart = False
    in_gap = False
    for index, row in enumerate(samples):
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
        timed = clock.observe(row['frame'], point, restart=restart, tag=index)
        restart = False
        if not timed:
            continue
        start, end = timed.start, timed.end
        (start_index, start_frame, before), (end_index, end_frame, after) = _frame(start), _frame(end)
        # Interpolated events can occur before the next observed sample.
        if start.estimated:
            start_index = bisect_left(samples, start_frame, key=lambda r: r['frame'])
        if end.estimated:
            end_index = bisect_left(samples, end_frame, key=lambda r: r['frame'])
        # Count gaps on [start_frame, end_frame), matching the CSV.
        # A shared estimated boundary affects BOTH neighboring laps.
        missing = after - before
        laps.append(Lap(
            lap_number=len(laps) + 1,
            start_frame=start_frame, end_frame=end_frame,
            start_time=start.at / fps, end_time=end.at / fps,
            lap_time=(end.at - start.at) / fps,
            traj_start_idx=start_index, traj_end_idx=end_index,
            has_gaps=missing > 0 or timed.estimated, missing_frames=missing,
            estimated=timed.estimated, start_estimated=start.estimated,
            end_estimated=end.estimated,
        ))
    return laps
