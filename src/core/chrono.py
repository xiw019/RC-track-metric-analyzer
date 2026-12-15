"""Race analysis for Replay: lap statistics, sectors, corners and records.

Lap statistics need only lap times. Sectors, comparisons and corners also need
floor positions, so they are left out when the track has no scale.
"""
from __future__ import annotations

import math

import numpy as np

CLEAN = 1.07          # Laps more than 7% slower than the median are mistakes.
BRAKING = -2.0        # m/s^2. Slowing harder than this starts a braking zone.
STEP = .05            # m between points on the reference line.
POINTS = 200          # Points per lap returned for charts and live gaps.
HOLD = .1             # s. A record must hold this long.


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


def lap_stats(times):
    if not times:
        return None
    t = np.array(times, float)
    median = float(np.median(t))
    clean = t < median * CLEAN
    good = t[clean]
    ordered = np.sort(t)
    runs = [float(t[i:i + 3].sum()) for i in range(len(t) - 2)]
    return dict(
        best=float(t.min()),
        average=float(good.mean()) if len(good) else None,
        best5=float(ordered[:5].mean()) if len(t) >= 5 else None,
        best3_run=min(runs) if runs else None,
        consistency=float(100 * (1 - good.std(ddof=1) / good.mean())) if len(good) >= 3 else None,
        clean=[bool(c) for c in clean],
        laps=len(t),
    )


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


def _lap_series(samples, lap):
    """Per-frame floor position, speed and acceleration through one lap."""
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
    return grid, xy, v, a, observed


def _progress(xy, ref):
    """Distance along the reference for each position, never going backwards."""
    i, out = 0, []
    reach = 60
    for p in xy:
        lo, hi = max(0, i - 6), min(len(ref), i + reach)
        j = lo + int(np.argmin(np.hypot(*(ref[lo:hi] - p).T)))
        i = max(i, j)
        out.append(i * STEP)
    return np.array(out)


def analyse_race(cars, fps):
    """Statistics for Replay. Cars carry samples and laps as returned by the API."""
    out = dict(cars={})
    for index, car in enumerate(cars, 1):
        times = [l['lap_time'] for l in car['laps']]
        stats = lap_stats(times)
        g = [s.get('g_total') for s in car['samples']]
        v = [s.get('speed') for s in car['samples']]
        frames = [s['frame'] for s in car['samples']]
        out['cars'][str(car.get('id', index))] = dict(
            stats=stats,
            top_speed=held(v, frames, fps),
            max_g=held(g, frames, fps),
            laps={},
        )
    _track(cars, fps, out)
    return out


def _track(cars, fps, out):
    series = {}
    for index, car in enumerate(cars, 1):
        for lap in car['laps']:
            s = _lap_series(car['samples'], lap)
            if s is not None:
                series[car.get('id', index), lap['lap_number']] = (lap, s)
    candidates = [(lap['lap_time'], key) for key, (lap, s) in series.items()
                  if s[4] > .9 and not lap.get('estimated') and not np.isnan(s[2]).all()]
    if not candidates:
        return
    _, ref_key = min(candidates)
    ref_xy = series[ref_key][1][1]
    path = _smooth(ref_xy, 7)
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    length = float(arc[-1])
    if length < 2:
        return
    grid = np.arange(0, length, STEP)
    ref = np.stack([np.interp(grid, arc, path[:, k]) for k in (0, 1)], 1)
    cuts = [0, length / 3, 2 * length / 3, length]
    sample_at = np.linspace(0, length, POINTS + 1)
    laps = {}
    for key, (lap, (frames, xy, v, a, observed)) in series.items():
        if observed < .6:
            continue
        q = _progress(xy, ref)
        if q[-1] < .9 * (len(ref) - 1) * STEP:
            continue
        elapsed = (frames - frames[0]) / (frames[-1] - frames[0]) * lap['lap_time']
        d = np.maximum.accumulate(q + np.arange(len(q)) * 1e-6)
        d = np.r_[d[:-1], max(d[-1], length)]
        at = lambda x: np.interp(x, d, elapsed)
        on_grid = lambda values: np.interp(grid, d, values)
        laps[key] = dict(
            time=at(sample_at), speed=np.interp(sample_at, d, _smooth(np.nan_to_num(v), 5)),
            v=on_grid(_smooth(np.nan_to_num(v), 5)), a=on_grid(a),
            sectors=[float(at(b) - at(a_)) for a_, b in zip(cuts, cuts[1:])],
            lap=lap,
        )
    if not laps:
        return
    corners = _corners(laps, grid, ref)
    out.update(length=length, sectors=cuts, distance=sample_at.tolist(),
               path=ref[np.minimum(len(ref) - 1, np.round(sample_at / STEP).astype(int))].tolist(),
               corners=[dict(name=f'T{n + 1}', distance=float(grid[apex]), start=float(grid[start]),
                             world=ref[apex].tolist()) for n, (start, apex) in enumerate(corners)])
    for (car_id, number), lap in laps.items():
        brakes = []
        for start, apex in corners:
            lo, hi = max(0, start - 25), min(len(grid) - 1, apex + 12)
            slowest = lo + int(np.argmin(lap['v'][lo:hi]))
            fastest = lo + int(np.argmax(lap['v'][lo:slowest + 1])) if slowest > lo else lo
            hard = np.flatnonzero(lap['a'][fastest:slowest + 1] < BRAKING)
            point = fastest + int(hard[0]) if len(hard) else fastest
            brakes.append(dict(before=float(grid[apex] - grid[point]), min_speed=float(lap['v'][slowest]),
                               world=ref[point].tolist()))
        out['cars'][str(car_id)]['laps'][str(number)] = dict(
            sectors=lap['sectors'], time=[round(float(x), 4) for x in lap['time']],
            speed=[round(float(x), 2) for x in lap['speed']], brakes=brakes)
    for car in out['cars'].values():
        rows = list(car['laps'].values())
        if rows:
            best = [min(r['sectors'][k] for r in rows) for k in range(3)]
            car['ideal'] = dict(time=sum(best), sectors=[
                dict(time=t, lap=int(next(n for n, r in car['laps'].items() if r['sectors'][k] == t)))
                for k, t in enumerate(best)])


def _corners(laps, grid, ref):
    """Braking zones shared by all cars, found from the average clean lap."""
    times = np.array([l['lap']['lap_time'] for l in laps.values()])
    median = np.median(times)
    clean = [l for l in laps.values() if l['lap']['lap_time'] < median * CLEAN] or list(laps.values())
    v = np.mean([l['v'] for l in clean], 0)
    a = np.mean([l['a'] for l in clean], 0)
    zone = a < BRAKING
    edges = np.flatnonzero(np.diff(np.r_[0, zone.astype(int), 0]))
    found = []
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start < 8:
            continue
        apex = start + int(np.argmin(v[start:min(len(v), end + 20)]))
        if found and start - found[-1][1] < 10:
            continue
        found.append((int(start), int(apex)))
    return found
