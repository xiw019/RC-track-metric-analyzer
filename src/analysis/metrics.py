"""Every number a driver reads about a Run, for a recording and for a Live capture.

Lap facts come from the clock in timing.py. This module turns them, and the
measured positions when a floor scale exists, into three things:

* channels on each sample: speed in km/h, signed acceleration in m/s² and
  longitudinal, lateral and combined G;
* one summary per car, the record that is stored and that every page loads;
* the lap comparison of the analysis desk: sectors, corners and the ideal lap.

Nothing here reads a database, a request or a video.
"""
from __future__ import annotations

from collections import deque
from itertools import groupby
import math

import cv2
import numpy as np

CLEAN = 1.07          # Laps more than 7% slower than the median are mistakes.
BRAKING = -2.0        # m/s^2. Slowing harder than this starts a braking zone.
MIN_BRAKING = .1      # m. A car that hardly moves does not brake for a corner.
BRAKE_HOLD = .1       # s. A shorter dip is jitter, and so is a shorter pause inside a zone.
STEP = .05            # m between points on the reference line.
PATH_WINDOW = 7 / 60  # s of smoothing on the reference line.
SPEED_WINDOW = 5 / 60 # s of smoothing on the speed curves.
POINTS = 200          # Points per lap returned for charts and live gaps.
HOLD = .1             # s. A record must hold this long.
CHORD = 4             # Steps spanned by one speed reading.
LIVE_GAP = .2         # s. A longer step between capture times starts a new run of positions.
THRESHOLD = 1.5       # m/s². Dead band for jitter.
GRAVITY = 9.80665     # m/s²
MIN_G_SPEED = .35     # m/s. Headings near rest are dominated by pixel jitter.

# The stored record of one car in one Run. A value is None when it cannot be measured.
SUMMARY = ('laps', 'last', 'best', 'average', 'consistency', 'ideal',
           'peak_speed', 'average_speed', 'distance', 'peak_g', 'observed')
MOTION = SUMMARY[6:]   # The part that comes from positions. The rest comes from laps.


def floor_points(points, matrix, lens=None):
    """Map camera pixels through an optional lens correction onto the floor plane of matrix."""
    xy = np.float64(points).reshape(-1, 1, 2)
    if lens:
        k = np.float64(lens['K'])
        xy = cv2.undistortPoints(xy, k, np.float64(lens['D']), P=k)
    return cv2.perspectiveTransform(xy, np.float64(matrix))[:, 0]


class Chord:
    """Speed in km/h along the chord over the last CHORD steps of one continuous run.

    Positions are in metres. A reading divides by rate/(t - t0), so t may be in
    seconds with rate 1 or in frames with the frame rate. A step longer than gap,
    a step back in time or a restart begins a new run with no reading.
    """

    def __init__(self, gap, rate=1.):
        self.gap, self.rate = gap, rate
        self.window = deque(maxlen=CHORD + 1)

    def reset(self):
        self.window.clear()

    def push(self, t, point, *, restart=False):
        """Return (speed or None, metres travelled since the previous position of this run)."""
        window = self.window
        if window and (restart or not 0 < t - window[-1][0] <= self.gap):
            window.clear()
        travelled = math.dist(point, window[-1][1]) if window else 0.
        window.append((t, point))
        first, origin = window[0]
        if t > first:
            return math.dist(point, origin) * self.rate / (t - first) * 3.6, travelled
        return None, travelled


class Motion:
    """Speed, distance and observed share of one Live car, from one position at a time.

    Capture times are uneven, so a peak must hold for HOLD seconds of readings
    without a break. G comes from even_samples.
    """

    def __init__(self):
        self.chord = Chord(LIVE_GAP)
        self.held = deque()
        self.peak = None
        self.total = self.distance = 0.
        self.readings = 0
        self.first = self.last = None
        self.seen = 0.

    def push(self, t, point):
        """Return the speed at this position, or None at the start of a run or without a floor scale."""
        if self.first is None:
            self.first = t
        elif 0 < t - self.last <= LIVE_GAP:
            self.seen += t - self.last
        self.last = t
        if point is None:
            return None
        speed, travelled = self.chord.push(t, point)
        self.distance += travelled
        if speed is None:
            self.held.clear()
            return None
        self.total += speed
        self.readings += 1
        self.held.append((t, speed))
        since = t - HOLD + 1e-6
        while len(self.held) > 1 and self.held[1][0] <= since:
            self.held.popleft()
        if self.held[0][0] <= since:
            slowest = min(value for _, value in self.held)
            self.peak = slowest if self.peak is None else max(self.peak, slowest)
        return speed

    def summary(self):
        observed = dict(observed=self.seen / (self.last - self.first)) if self.last != self.first else {}
        if not self.readings:
            return observed
        return dict(observed, peak_speed=self.peak, average_speed=self.total / self.readings, distance=self.distance)


def even_samples(times, floor):
    """Live positions on even frames, as (samples, fps). floor is in metres, or None without a scale.

    A frame is observed when positions at most LIVE_GAP apart surround it.
    """
    if len(times) < 2:
        return [], 30
    t = np.array(times)
    fps = max(1, round(1 / float(np.median(np.diff(t)))))
    frames = np.arange(math.ceil(t[0] * fps - 1e-6), math.floor(t[-1] * fps + 1e-6) + 1)
    at = frames / fps
    after = np.clip(np.searchsorted(t, at), 1, len(t) - 1)
    observed = t[after] - t[after - 1] <= LIVE_GAP
    world = np.stack([np.interp(at, t, axis) for axis in np.array(floor).T], 1).tolist() if floor else None
    return [dict(frame=int(frame), observed=bool(seen), state='tracked' if seen else 'lost',
                 world=world[i] if seen and world else None)
            for i, (frame, seen) in enumerate(zip(frames, observed))], fps


def measure(samples, fps, project, calibrated):
    """Annotate floor positions and speeds in place. Return the metres travelled while observed."""
    chord = Chord(1, fps)
    distance = 0.0
    for row in samples:
        frame = row['frame']
        row['speed'] = None
        point = None if row.get('state') == 'lost' else project(row, frame)
        row['world'] = point
        if 'recovery' in row:
            recovery = row['recovery']
            row['recovery'] = dict(recovery, world=project(recovery, frame))
        if not calibrated or not row['observed'] or point is None:
            chord.reset()
            continue
        row['speed'], travelled = chord.push(frame, point, restart=row.get('state') == 'corrected')
        distance += travelled
    return distance


def _g_readings(xy, fps, step, times, weights, slope):
    """Estimate turn rate and ground speed on the same centered window as dv/dt.

    Ground coordinates follow the image convention (+Y down), so positive
    direction changes are right turns. Course angle need not equal car yaw.
    """
    delta = xy[step:] - xy[:-step]
    speeds = np.linalg.norm(delta, axis=1) * fps / step
    tangent = np.correlate(speeds, slope, mode='valid')
    course = np.unwrap(np.arctan2(delta[:,1], delta[:,0]))
    mean_weights = weights / weights.sum()
    omega = np.correlate(course, slope, mode='valid')
    speed = np.correlate(speeds, mean_weights, mode='valid')
    # A constant-radius chord underestimates arc speed on fast corners.
    speed /= np.sinc(np.clip(omega * step / fps, -np.pi, np.pi) / (2*np.pi))
    # Reject low-speed, reversing and inconsistent heading windows. Compute
    # weighted residual variance without allocating a frame x window matrix.
    mean = np.correlate(course, mean_weights, mode='valid')
    variance = np.correlate(course**2, mean_weights, mode='valid') - mean**2
    residual = variance - omega**2 * np.dot(mean_weights, times**2)
    reliable = ((speed >= MIN_G_SPEED) & (residual <= math.radians(24)**2)
                & (np.abs(omega) * step / fps < np.pi))
    return zip(tangent, speed, omega, reliable)


def acceleration(samples, fps):
    """Signed tangential acceleration and planar G values for continuous runs."""
    radius = max(5, round(.18 * fps))
    # A short chord suppresses frame-to-frame localization noise. Its time stamp
    # is the midpoint of its endpoints. Slope gives signed tangential acceleration.
    step = max(1, round(.065 * fps))
    times = (np.arange(2*radius + 1 - step) + step/2 - radius) / fps
    weights = np.maximum(.25, 1 - (times/(radius/fps))**2)
    slope = weights * times / (weights * times**2).sum()
    for s in samples:
        s['accel'] = s['phase'] = None
        s['g_long'] = s['g_lat'] = s['g_total'] = s['turn_rate_dps'] = None
    run = []
    for row in [*samples, None]:
        valid = row and row['observed'] and row['world'] is not None
        if run and (not valid or row['frame'] != run[-1]['frame'] + 1 or row.get('state') == 'corrected'):
            if len(run) > 2*radius:
                xy = np.array([s['world'] for s in run])
                values = _g_readings(xy, fps, step, times, weights, slope)
                for target, (value, speed, omega, reliable) in zip(run[radius:], values):
                    target['accel'] = float(value)
                    target['phase'] = 'accel' if value > THRESHOLD else 'decel' if value < -THRESHOLD else 'steady'
                    if reliable:
                        target['g_long'] = float(value / GRAVITY)
                        target['g_lat'] = float(speed * omega / GRAVITY)
                        target['g_total'] = math.hypot(target['g_long'], target['g_lat'])
                        target['turn_rate_dps'] = math.degrees(omega)
            run = []
        if valid:
            run.append(row)


def held(values, frames, fps):
    """Highest value kept for at least HOLD seconds of consecutive frames."""
    width = max(2, round(HOLD * fps) + 1)
    best = None
    run_v, run_f = [], []
    for value, frame in [*zip(values, frames), (None, None)]:
        if value is None or (run_f and frame != run_f[-1] + 1):
            if len(run_v) >= width:
                window = np.lib.stride_tricks.sliding_window_view(np.array(run_v), width)
                peak = float(window.min(1).max())
                best = peak if best is None else max(best, peak)
            run_v, run_f = [], []
        if value is not None:
            run_v.append(value)
            run_f.append(frame)
    return best


def _lap_values(times):
    """The average is the clean average. It leaves out laps slower than CLEAN times the median."""
    if not times:
        return {}
    t = np.array(times, float)
    good = t[t < float(np.median(t)) * CLEAN]
    return dict(
        last=float(t[-1]),
        best=float(t.min()),
        average=float(good.mean()) if len(good) else None,
        consistency=float(100 * (1 - good.std(ddof=1) / good.mean())) if len(good) >= 3 else None,
    )


def motion_summary(samples, fps, distance):
    """Motion values of one car. Speeds are km/h, distance is metres or None without a scale."""
    frames = [s['frame'] for s in samples]
    speeds = [s['speed'] for s in samples if s.get('speed') is not None]
    return dict(peak_speed=held([s.get('speed') for s in samples], frames, fps),
                average_speed=float(np.mean(speeds)) if speeds else None,
                distance=distance,
                peak_g=held([s.get('g_total') for s in samples], frames, fps),
                observed=sum(bool(s.get('observed', True)) for s in samples) / max(1, len(samples)))


def car_summary(durations, motion=None, ideal=None):
    """The one stored record of a car in a Run, from its lap durations in driving order.

    A recording adds motion_summary and a Live capture adds Motion.summary. In a
    recording, when laps could be aligned by distance, ideal is the ideal lap.
    """
    return dict(dict.fromkeys(SUMMARY), laps=len(durations), ideal=ideal, **_lap_values(durations), **(motion or {}))


def vehicle_summaries(cars):
    """One record per vehicle across its Stints or recorded tracks, which join in row order.

    A vehicle with one row keeps that stored record. For several rows, a peak is the
    highest and the distance is the sum. The stored records do not hold the sample
    counts that a joined average speed or observed share needs, so those are None.
    """
    grouped = {}
    for car in cars:
        grouped.setdefault(car['vehicle_id'], []).append(car)
    return [dict(vehicle_id=key, cars=[car['id'] for car in rows],
                 **(rows[0]['summary'] if len(rows) == 1 else _joined(rows))) for key, rows in grouped.items()]


def _joined(rows):
    # Two tracks of one recording can be stored out of driving order.
    laps = [lap for _, run in groupby(rows, key=lambda row: row['run'])
            for lap in sorted((lap for row in run for lap in row['laps']), key=lambda lap: lap['at'])]
    found = {name: [row['summary'][name] for row in rows if row['summary'][name] is not None]
             for name in ('peak_speed', 'peak_g', 'distance')}
    motion = dict(peak_speed=max(found['peak_speed'], default=None), peak_g=max(found['peak_g'], default=None),
                  distance=sum(found['distance']) if found['distance'] else None)
    # Sector times share their cuts only within one recording or one Live Run.
    splits = [lap['sectors'] for lap in laps if lap.get('sectors')]
    if len({(row['run'], row.get('link')) for row in rows}) > 1:
        splits = []
    return car_summary([lap['duration'] for lap in laps if lap['duration'] is not None], motion, sum(map(min, zip(*splits))) if splits else None)


def _window(lap, frames, seconds):
    """An odd number of frames that spans the same time at every frame rate.

    A fixed number of frames cuts more off each corner at a low rate, which shortens the lap.
    """
    rate = (frames[-1] - frames[0]) / lap['lap_time']
    return 2 * round((seconds * rate - 1) / 2) + 1


def _smooth(values, size):
    size = min(size, len(values) - (1 - len(values) % 2))
    if size < 3:
        return values
    kernel = np.ones(size) / size
    pad = size // 2
    padded = np.pad(values, ((pad, pad),) + ((0, 0),) * (values.ndim - 1), mode='edge')
    if values.ndim == 1:
        return np.convolve(padded, kernel, 'valid')
    return np.stack([np.convolve(padded[:, k], kernel, 'valid') for k in range(values.shape[1])], 1)


def lap_series(samples, lap):
    """Per-frame floor position, speed and acceleration through one lap, with its braking zones."""
    rows = [s for s in samples
            if lap['start_frame'] <= s['frame'] <= lap['end_frame'] and s.get('world') is not None]
    if len(rows) < 8:
        return None
    frames = np.array([s['frame'] for s in rows], float)
    world = np.array([s['world'] for s in rows], float)
    grid = np.arange(lap['start_frame'], lap['end_frame'] + 1, dtype=float)
    observed = sum(1 for s in rows if s['observed']) / len(grid)
    xy = np.stack([np.interp(grid, frames, world[:, k]) for k in (0, 1)], 1)
    speeds = [(s['frame'], s['speed']) for s in rows if s.get('speed') is not None]
    accel = [(s['frame'], s['accel']) for s in rows if s.get('accel') is not None]
    v = np.interp(grid, *map(np.array, zip(*speeds))) if speeds else np.full(len(grid), np.nan)
    a = np.interp(grid, *map(np.array, zip(*accel))) if accel else np.zeros(len(grid))
    return grid, xy, v, a, observed, _braking(grid, accel, lap)


def _braking(grid, accel, lap):
    """The first and last index on grid of each zone in which the car slows hard.

    accel has (frame, value) of the measured frames only. A zone that was under way at the
    start of the lap or when a gap ended has no known braking point and is left out.
    """
    hold = BRAKE_HOLD * (lap['end_frame'] - lap['start_frame']) / lap['lap_time']
    measured = np.isin(grid, [frame for frame, _ in accel])
    slowing = np.zeros(len(grid), bool)
    slowing[measured] = [value < BRAKING for _, value in accel]
    edges = np.flatnonzero(np.diff(np.r_[0, slowing.astype(int), 0]))
    zones = []
    for start, end in zip(edges[::2], edges[1::2] - 1):
        if zones and start - zones[-1][1] - 1 < hold:
            zones[-1][1] = end
        else:
            zones.append([start, end])
    return [(int(start), int(end)) for start, end in zones
            if end - start + 1 >= hold and start > 0 and measured[start - 1]]


def _progress(xy, ref):
    """Distance along the reference for each position, never going backwards."""
    i, out = 0, []
    reach = 60
    for p in xy:
        lo, hi = max(0, i - 6), min(len(ref), i + reach)
        j = lo + int(np.argmin(np.hypot(*(ref[lo:hi] - p).T)))
        i = max(i, j)
        # The nearest place on the two segments that meet at this point, not just the point.
        a, b = ref[max(0, i - 1)], ref[min(len(ref) - 1, i + 1)]
        along = float((p - ref[i]) @ (b - a) / max(float((b - a) @ (b - a)), 1e-9)) * (2 if 0 < i < len(ref) - 1 else 1)
        out.append(min(max(i + min(max(along, -.5), .5), 0), len(ref) - 1) * STEP)
    return np.maximum.accumulate(out)


def analyse_race(cars, fps, distances=None):
    """Summaries and the lap comparison. Cars carry samples and laps as returned by the API.

    distances maps a car id to its metres travelled, or is None without a floor scale.
    """
    out = dict(cars={})
    for car in cars:
        times = [l['lap_time'] for l in car['laps'] if l['lap_time'] is not None]
        summary = car_summary(times, motion_summary(car['samples'], fps, distances and distances.get(car['id'])))
        out['cars'][str(car['id'])] = dict(
            summary=summary,
            laps={},
        )
    series = {}
    for car in cars:
        for lap in car['laps']:
            s = None if lap['lap_time'] is None else lap_series(car['samples'], lap)
            if s is not None:
                series[car['id'], lap['lap_number']] = (lap, s)
    found = align_laps(series)
    if not found:
        return out
    out.update({key: found[key] for key in ('length', 'path', 'corners')})
    for (car_id, number), lap in found['laps'].items():
        out['cars'][str(car_id)]['laps'][str(number)] = dict(
            sectors=lap['sectors'], time=[round(float(x), 4) for x in lap['time']],
            speed=[round(float(x), 2) for x in lap['speed']], braking=lap['braking'])
    for car in out['cars'].values():
        rows = list(car['laps'].values())
        if rows:
            best = [min(r['sectors'][k] for r in rows) for k in range(3)]
            car['ideal'] = dict(time=sum(best), sectors=[
                dict(time=t, lap=int(next(n for n, r in car['laps'].items() if r['sectors'][k] == t)))
                for k, t in enumerate(best)])
            car['summary']['ideal'] = car['ideal']['time']
    return out


def align_laps(series, reference=None):
    """Align laps by distance along the reference, which is the fastest well observed lap by default.

    series maps (car, lap number) to (lap, lap_series). None when no lap can be the reference.
    """
    candidates = [(lap['lap_time'], key) for key, (lap, s) in series.items()
                  if s[4] > .9 and not np.isnan(s[2]).all()]
    if not candidates:
        return None
    ref_key = reference or min(candidates)[1]
    ref_lap, (ref_frames, ref_xy, *_) = series[ref_key]
    path = _smooth(ref_xy, _window(ref_lap, ref_frames, PATH_WINDOW))
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    length = float(arc[-1])
    if length < 2:
        return None
    grid = np.arange(0, length, STEP)
    ref = np.stack([np.interp(grid, arc, path[:, k]) for k in (0, 1)], 1)
    cuts = [0, length / 3, 2 * length / 3, length]
    sample_at = np.linspace(0, length, POINTS + 1)
    laps = {}
    for key, (lap, (frames, xy, v, a, observed, braking)) in series.items():
        if observed < .6:
            continue
        q = _progress(xy, ref)
        speed = _smooth(np.nan_to_num(v), _window(lap, frames, SPEED_WINDOW))
        if q[-1] < .9 * (len(ref) - 1) * STEP:
            continue
        elapsed = (frames - frames[0]) / (frames[-1] - frames[0]) * lap['lap_time']
        d = np.maximum.accumulate(q + np.arange(len(q)) * 1e-6)
        d = np.r_[d[:-1], max(d[-1], length)]
        at = lambda x: np.interp(x, d, elapsed)
        on_grid = lambda values: np.interp(grid, d, values)
        laps[key] = dict(
            time=at(sample_at), speed=np.interp(sample_at, d, speed),
            v=on_grid(speed), a=on_grid(a),
            sectors=[float(at(b) - at(a_)) for a_, b in zip(cuts, cuts[1:])],
            # Where the car starts and stops slowing hard, in metres and in seconds of the lap.
            braking=[dict(start=round(float(d[i]), 2), end=round(float(min(d[j], length)), 2),
                          at=round(float(elapsed[i]), 4), until=round(float(elapsed[j]), 4),
                          speed=round(float(speed[i]), 2)) for i, j in braking
                     if min(d[j], length) - d[i] >= MIN_BRAKING],
            lap=lap,
        )
    if not laps:
        return None
    return dict(length=length, reference=ref_key, laps=laps,
                path=ref[np.minimum(len(ref) - 1, np.round(sample_at / STEP).astype(int))].tolist(),
                corners=[dict(name=f'T{n + 1}', distance=float(grid[apex]), world=ref[apex].tolist())
                         for n, apex in enumerate(_corners(laps, grid))])


def lap_frames(fps, number, start, end):
    """The bounds of a lap in seconds, as the lap that lap_series reads."""
    return dict(lap_number=number, lap_time=end - start, start_frame=math.ceil(start * fps),
                end_frame=math.ceil(end * fps))


def aligned_lap(reference, lap):
    """Readings of one lap at equal distances along a reference lap, or None.

    Both are (samples, fps, start, end) with measured samples and seconds. Every lap that uses
    the same reference has the same place on the track at the same index.
    """
    def series(samples, fps, start, end):
        bounds = lap_frames(fps, 0, start, end)
        return bounds, lap_series(samples, bounds)
    laps = dict(reference=series(*reference), lap=series(*lap))
    if any(found is None for _, found in laps.values()):
        return None
    # The corners come from the reference alone, so they do not differ between two laps.
    base = align_laps(dict(reference=laps['reference']), 'reference')
    found = align_laps(laps, 'reference')
    if not base or not found or 'lap' not in found['laps']:
        return None
    samples, fps, start, _ = lap
    aligned = found['laps']['lap']
    channels = {name: _along(samples, field, start + aligned['time'], fps)
                for name, field in (('acceleration', 'accel'), ('lateral', 'g_lat'), ('longitudinal', 'g_long'))}
    return dict(length=base['length'], corners=base['corners'], time=aligned['time'].round(4).tolist(),
                braking=aligned['braking'],
                channels=dict(speed=aligned['speed'].round(2).tolist(), **channels))


def _along(samples, field, times, fps):
    """A reading at each time. A time without a measured reading beside it has None."""
    rows = [(s['frame'] / fps, s[field]) for s in samples if s.get(field) is not None]
    if not rows:
        return [None] * len(times)
    at, values = np.array(rows).T
    near = np.abs(at[np.abs(at[:, None] - times).argmin(axis=0)] - times) <= LIVE_GAP
    return [round(float(v), 3) if ok else None for v, ok in zip(np.interp(times, at, values), near)]


def _corners(laps, grid):
    """Braking zones shared by all cars, found from the average clean lap."""
    times = np.array([l['lap']['lap_time'] for l in laps.values()])
    median = np.median(times)
    clean = [l for l in laps.values() if l['lap']['lap_time'] < median * CLEAN] or list(laps.values())
    v = np.mean([l['v'] for l in clean], 0)
    a = np.mean([l['a'] for l in clean], 0)
    zone = a < BRAKING
    edges = np.flatnonzero(np.diff(np.r_[0, zone.astype(int), 0]))
    found, last = [], -10
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start < 8:
            continue
        apex = start + int(np.argmin(v[start:min(len(v), end + 20)]))
        if start - last < 10:
            continue
        last = apex
        found.append(apex)
    return found
