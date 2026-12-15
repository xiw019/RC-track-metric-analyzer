"""Speed, acceleration and G values from ground positions.

One weighted cubic fit of x(t) and y(t) around each sample gives the velocity
and the acceleration at that sample. Speed, tangential acceleration, lateral
acceleration and turn rate all come from this one centered estimate, so they
agree with each other and have no time lag.

Forward is the direction of travel. Ground Y increases downwards, as in the
image, so a positive lateral value and a positive turn rate are right turns.
"""
from __future__ import annotations

import math

import numpy as np

THRESHOLD = 1.5    # m/s², dead band for jitter
GRAVITY = 9.80665  # m/s²
MIN_G_SPEED = .35  # m/s, the direction of travel near rest is dominated by pixel jitter
_ORDER = 3
_PROBE = .10       # s, half window that measures the position noise
_SHORT, _LONG = .08, .22   # s, limits of the half window


def _weights(offsets, radius):
    return np.maximum(.1, 1 - (offsets / (radius + 1))**2)


def _kernels(lo, hi, radius, fps):
    """Rows that turn the positions at offsets lo..hi into position, velocity and acceleration."""
    offsets = np.arange(lo, hi + 1)
    w = _weights(offsets, radius)
    # A short run has too few points for a cubic. Two points give a chord.
    # A one-sided cubic follows the jitter, so the ends of a run use a parabola.
    order = max(1, min(_ORDER if -lo == hi else 2, len(offsets) - 2))
    design = np.vander(offsets / fps, order + 1, increasing=True) * w[:, None]
    solve = np.linalg.pinv(design) * w[None, :]
    return solve[0], solve[1], 2 * solve[2] if order > 1 else None


def _fit(xy, radius, fps):
    """Smoothed position, velocity and acceleration of one continuous run."""
    n = len(xy)
    position = np.full((n, 2), np.nan)
    velocity = np.full((n, 2), np.nan)
    accel = np.full((n, 2), np.nan)
    if n < 2:
        return position, velocity, accel
    if n > 2 * radius:
        kp, kv, ka = _kernels(-radius, radius, radius, fps)
        middle = slice(radius, n - radius)
        for axis in (0, 1):
            position[middle, axis] = np.correlate(xy[:, axis], kp, 'valid')
            velocity[middle, axis] = np.correlate(xy[:, axis], kv, 'valid')
            accel[middle, axis] = np.correlate(xy[:, axis], ka, 'valid')
    # Near the ends the window is one-sided. The velocity is usable there,
    # the acceleration is not.
    for i in [*range(min(radius, n)), *range(max(radius, n - radius), n)]:
        lo, hi = max(0, i - radius), min(n - 1, i + radius)
        kp, kv, _ = _kernels(lo - i, hi - i, radius, fps)
        position[i] = kp @ xy[lo:hi + 1]
        velocity[i] = kv @ xy[lo:hi + 1]
    return position, velocity, accel


def _runs(samples):
    run = []
    for row in [*samples, None]:
        valid = row and row['observed'] and row['world'] is not None
        if run and (not valid or row['frame'] != run[-1]['frame'] + 1 or row.get('state') == 'corrected'):
            yield run
            run = []
        if valid:
            run.append(row)


def _noise(tracks, fps):
    """Position noise per axis in metres, from what a short cubic does not explain."""
    radius = max(_ORDER, round(_PROBE * fps))
    rest = []
    for xy in tracks:
        if len(xy) > 2 * radius:
            smooth = _fit(xy, radius, fps)[0][radius:len(xy) - radius]
            rest.append((xy[radius:len(xy) - radius] - smooth).ravel())
    if not rest:
        return None
    rest = np.concatenate(rest)
    kp = _kernels(-radius, radius, radius, fps)[0]
    # The fit takes away a part of the noise too. kp[radius] is that part.
    # The 90th percentile, not the median: the occasional jump of a tracked box
    # hurts the acceleration most, and the window must be long enough for it.
    return float(np.percentile(np.abs(rest), 90)) / 1.6449 / math.sqrt(max(1e-6, 1 - kp[radius]))


def half_window(noise, fps):
    """Half window in seconds. Exact positions permit a short window, which keeps
    brake and corner peaks. Noisy positions need a longer one."""
    if noise is None:
        return .16
    return float(np.clip(_SHORT + 8.5 * noise * (60 / fps)**.4, _SHORT, _LONG))


def measure(samples, fps):
    """Set speed (km/h), accel (m/s²), phase and G values on each sample.

    A value is None where the car was not measured, at a tracking break, and
    for acceleration within one half window of a break. Returns the measured
    distance in metres and the half window in seconds.
    """
    for s in samples:
        s['speed'] = s['accel'] = s['phase'] = None
        s['g_long'] = s['g_lat'] = s['g_total'] = s['turn_rate_dps'] = None
    runs = list(_runs(samples))
    tracks = [np.array([s['world'] for s in run], float) for run in runs]
    half = half_window(_noise(tracks, fps), fps)
    radius = max(_ORDER, round(half * fps))
    distance = 0.
    for run, xy in zip(runs, tracks):
        _, velocity, accel = _fit(xy, radius, fps)
        speed = np.linalg.norm(velocity, axis=1)
        if np.isfinite(speed).all():
            distance += float(speed.sum() - (speed[0] + speed[-1]) / 2) / fps
        for k, (row, v, a, pace) in enumerate(zip(run, velocity, accel, speed)):
            # The first sample after a break has no speed: the car was just found or placed.
            if not k or not math.isfinite(pace):
                continue
            row['speed'] = float(pace * 3.6)
            if not np.isfinite(a).all():
                continue
            if pace < 1e-6:
                along = lateral = 0.
            else:
                along = float(v @ a / pace)
                lateral = float((v[0] * a[1] - v[1] * a[0]) / pace)
            row['accel'] = along
            row['phase'] = 'accel' if along > THRESHOLD else 'decel' if along < -THRESHOLD else 'steady'
            if pace >= MIN_G_SPEED:
                row['g_long'] = along / GRAVITY
                row['g_lat'] = lateral / GRAVITY
                row['g_total'] = math.hypot(row['g_long'], row['g_lat'])
                row['turn_rate_dps'] = math.degrees(lateral / pace)
    return distance, half
