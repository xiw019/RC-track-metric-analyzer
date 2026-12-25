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

import numpy as np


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


# Seconds. A car that no frame measured for longer can have passed the line unseen, wherever it was
# seen before and after. Such a loss ends the lap in progress in both inputs. The next crossing starts
# a new lap, and the span between the two crossings has no lap time.
LOST = .4


@dataclass(frozen=True, slots=True)
class Policy:
    """What one input lets the clock assume. Times and distances are in the caller's units."""

    # Shortest lap.
    minimum: float
    # Longest step between two observations of continuous tracking.
    gap: float
    # LOST in the caller's units. Between gap and lost a straight segment joins the two
    # observations and may hold one estimated crossing. Nothing is timed across a longer step.
    lost: float
    # True times one direction, fixed by the first crossing, once per circuit: a
    # crossing counts after the car moved more than leave away from the line and
    # the minimum has passed, and any other crossing is ignored. False pairs each
    # crossing with the next one in the same direction, and every crossing restarts
    # the lap.
    lock: bool
    leave: float = 0.
    # A step longer than min(cap, base + rate * elapsed) belongs to another car.
    reach: tuple[float, float, float] | None = None


# Capture seconds and preview pixels. Detections can jump between cars, so an
# implausible step also ends the lap in progress.
LIVE = Policy(minimum=1., gap=LOST, lost=LOST, lock=True, leave=45., reach=(25., 2600., 380.))


def recorded(fps):
    """Frames. A reviewed track keeps its identity through a gap, so a short gap is joined."""
    return Policy(minimum=max(1., .5 * fps), gap=1., lost=max(1., LOST * fps), lock=False)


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
    """The span between two crossings. It is one timed circuit when whole.

    The car was lost during a span that is not whole, so it can hold several circuits.
    """

    start: Crossing
    end: Crossing
    whole: bool = True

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
        # Without a line the clock times nothing.
        self.line = FinishLine(*finish) if finish else None
        self.policy = policy
        self.previous = None
        self.prior_side = 0.
        self.start: Crossing | None = None
        self.interrupted: Crossing | None = None    # start of the lap that a loss ended
        self.direction = None
        self.away = False
        self.missed = 0.

    def _same_car(self, elapsed, old, point):
        if elapsed <= 0:
            return False
        if self.policy.reach:
            base, rate, cap = self.policy.reach
            return math.dist(old, point) <= min(cap, base + rate * elapsed)
        return True

    def observe(self, at, point, *, restart=False, tag=None) -> Passage | None:
        """Add one measured position and return the span that it completes.

        restart tells that the position does not continue the previous one.
        """
        if self.line is None:
            return None
        policy = self.policy
        current = self.line.coordinates(point)
        previous, self.previous = self.previous, (at, point, current, tag) if current else None
        if previous and not restart and at - previous[0] > policy.lost:
            self.interrupted = self.interrupted or self.start
            self.start = None
            self.prior_side = 0.
            self.missed += at - previous[0] - policy.gap
            return None
        if not current or not previous or restart or not self._same_car(at - previous[0], previous[1], point):
            self.start = self.interrupted = None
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
            self.start = self.interrupted = None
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
        whole = start is not None
        start, self.interrupted = start or self.interrupted, None
        if start and start.forward == crossing.forward and crossing.at - start.at >= policy.minimum:
            return Passage(start, crossing, whole)
        return None


@dataclass
class Lap:
    """One interval between crossings of a recording. Frame indices round up to the next video frame."""
    lap_number: int
    start_frame: int
    end_frame: int
    start_time: float       # interpolated seconds from video start
    end_time: float
    lap_time: float | None  # None when the car was lost too long to know how often it passed the line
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
    stretch of at most LOST is a straight, constant-speed segment between two
    observations for lap timing only. It can yield at most one crossing. A longer
    loss leaves the lap without a time. No extrapolation at either end and no shared
    segment across a manual reset.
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
            lap_time=timed.duration / fps if timed.whole else None,
            traj_start_idx=start_index, traj_end_idx=end_index,
            has_gaps=missing > 0 or timed.estimated, missing_frames=missing,
            estimated=timed.estimated, start_estimated=start.estimated,
            end_estimated=end.estimated,
        ))
    return laps


STRAIGHT = math.radians(12)   # Largest bend between the two half windows of a straight.
WINDOW = .1                   # Half window, as a share of the diagonal of the path's bounding box.
SPACING = 1 / 256             # Distance between resampled points, as the same share.
MARGIN = 1.5                  # Car sizes added beyond the outermost pass on each side.
CONTINUOUS = .25              # s. A longer step between two positions starts a new run of the path.


def default_finish(path, car, *, gap, margin=MARGIN):
    """Choose a finish line for a driver who placed none: across the entry of the longest straight.

    path lists (time, (x, y)) of the measured positions of one car in driving order,
    in any one coordinate system. car is the size of the car in the same units and
    gap the longest step in time between two positions of one continuous run.

    Let D be the diagonal of the bounding box of the path. Each continuous run is
    resampled every D/256 along its length. The bend at a point is the angle between
    the chord that arrives over the previous 0.1 D and the chord that leaves over
    the next 0.1 D. A straight is a maximal run of points whose bend is at most 12
    degrees. The longest straight wins, then the lower mean bend, then the earlier
    one. Without any straight the single point of lowest bend stands in. The entry
    lies 0.1 D after the first point of the straight in the driving direction, or
    in the middle of a straight shorter than 0.2 D, so the corner that leads onto
    the straight is behind it.

    The line passes through the entry at a right angle to the chord over the next
    0.1 D. On each side it
    reaches margin car sizes beyond the outermost pass of this car through that part of
    the track in the same direction, and never more than halfway to any other pass,
    so a neighbouring lane cannot cross it.

    Return dict(line=[a, b], at=time of the entry, whole=the path holds the start of that
    straight) or None when the path moves less than six car sizes or has no continuous
    run of 0.2 D.
    """
    runs, run = [], []
    for at, point in path:
        if run and not 0 < at - run[-1][0] <= gap:
            runs.append(run)
            run = []
        run.append((at, point[0], point[1]))
    runs.append(run)
    points = np.array([row[1:] for run in runs for row in run], float).reshape(-1, 2)
    if len(points) < 2 or not car > 0:
        return None
    extent = float(np.hypot(*(points.max(0) - points.min(0))))
    if not extent >= 6 * car:
        return None
    spacing, half = extent * SPACING, round(WINDOW / SPACING)
    best = None
    for run in runs:
        rows = np.array(run, float)
        arc = np.r_[0, np.cumsum(np.hypot(*np.diff(rows[:, 1:], axis=0).T))]
        moved = np.r_[True, np.diff(arc) > 0]
        rows, arc = rows[moved], arc[moved]
        grid = np.arange(0, arc[-1], spacing)
        if len(grid) <= 2 * half:
            continue
        at, x, y = (np.interp(grid, arc, rows[:, k]) for k in range(3))
        xy = np.stack([x, y], 1)
        arrive, leave = xy[half:-half] - xy[:-2 * half], xy[2 * half:] - xy[half:-half]
        bend = np.abs(np.arctan2(arrive[:, 0] * leave[:, 1] - arrive[:, 1] * leave[:, 0], (arrive * leave).sum(1)))
        edges = np.flatnonzero(np.diff(np.r_[0, (bend <= STRAIGHT).astype(int), 0]))
        spans = list(zip(edges[::2], edges[1::2])) or [(int(bend.argmin()), int(bend.argmin()) + 1)]
        for first, end in spans:
            straight = bend[first] <= STRAIGHT
            rank = (straight, end - first if straight else 0, -float(bend[first:end].mean()))
            if best is None or rank > best[0]:
                # Step past the corner: by one half window, or to the middle of a shorter straight.
                step = min(half, (end - first - 1) // 2)
                entry = first + step
                heading = leave[entry] if step else arrive[entry] + leave[entry]
                best = rank, xy[entry + half], heading, float(at[entry + half]), bool(first > 0)
    if best is None:
        return None
    _, entry, heading, at, whole = best
    heading = heading / np.hypot(*heading)
    normal = np.array([-heading[1], heading[0]])
    # Where every step of the path meets the endless line through the entry.
    ahead = np.concatenate([(np.array(run, float)[:, 1:] - entry) @ heading for run in runs])
    aside = np.concatenate([(np.array(run, float)[:, 1:] - entry) @ normal for run in runs])
    joined = np.concatenate([np.r_[np.ones(len(run) - 1, bool), False] for run in runs])
    index = np.flatnonzero(joined[:-1] & (ahead[:-1] * ahead[1:] <= 0) & (ahead[:-1] != ahead[1:]))
    share = ahead[index] / (ahead[index] - ahead[index + 1])
    offset = aside[index] + share * (aside[index + 1] - aside[index])
    forward = ahead[index + 1] > ahead[index]
    reach = []
    for side in (-1, 1):
        passes = np.sort(side * offset[forward & (side * offset >= 0)])
        others = side * offset[~forward & (side * offset > 0)]
        outer = 0.
        for value in passes:
            # Passes of this straight lie within one car size of each other.
            if value - outer > car:
                others = np.r_[others, value]
                break
            outer = value
        limit = outer + margin * car
        if len(others):
            limit = min(limit, (outer + float(others.min())) / 2)
        reach.append(side * limit)
    return dict(line=[(entry + reach[0] * normal).tolist(), (entry + reach[1] * normal).tolist()], at=at, whole=whole)


def measured_finish(rows, *, gap, margin=MARGIN):
    """default_finish for one car that a camera measured.

    rows lists (time, camera point, longer side of the box in pixels or None, floor
    point in metres or None) in driving order. The line is chosen on the floor when the rows
    have floor points and in the picture otherwise.
    """
    sizes = [row[2] for row in rows if row[2]]
    if len(rows) < 2 or not sizes:
        return None
    world = rows[0][3] is not None
    size = float(np.median(sizes))
    if world:
        # Metres per pixel along the path turn the size of the box into metres.
        steps = [(math.dist(a[3], b[3]), math.dist(a[1], b[1])) for a, b in zip(rows, rows[1:])]
        scale = [metres / pixels for metres, pixels in steps if pixels > 1]
        if not scale:
            return None
        size *= float(np.median(scale))
    return default_finish([(row[0], row[3] if world else row[1]) for row in rows], size, gap=gap,
                          margin=margin)
