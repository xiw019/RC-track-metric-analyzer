"""Calibration, measured motion and lap timing for a recorded session."""
from __future__ import annotations

import math
from bisect import bisect_left
from collections import deque
from dataclasses import asdict

import cv2
import numpy as np

from ..core.bird import TrackPlane, acceleration
from ..core.chrono import analyse_race
from ..core.homography import HomographyTransform, RectangleSpec
from ..core.lap_detector import LapDetector
from .schemas import Calibration, TimingLine


def _place(samples, project):
    for row in samples:
        row['world'] = None if row.get('state') == 'lost' else project(row, row['frame'])
        if 'recovery' in row:
            recovery = row['recovery']
            row['recovery'] = dict(recovery, world=project(recovery, row['frame']))


def _driven_area(cars):
    """Floor area of the timed laps, with room for a wide line. None without laps.

    A car that someone lifts off the track stays in view, but its position on
    the floor is then meaningless. Laps show where the floor really is.
    """
    hulls = []
    for car in cars:
        samples = car['samples']
        for lap in car['laps']:
            points = np.float32([row['world'] for row in samples[lap['traj_start_idx']:lap['traj_end_idx'] + 1]
                                 if row['observed'] and row['world'] is not None])
            if len(points) >= 3:
                hull = cv2.convexHull(points)
                hulls.append((cv2.contourArea(hull), hull))
    # A car can be lifted and put back within a lap. Such a lap covers too much.
    typical = np.median([area for area, _ in hulls]) if hulls else 0
    if typical <= 0:
        return None
    area = cv2.convexHull(np.concatenate([hull for size, hull in hulls if size <= 1.5 * typical]))
    return area, max(.75, .1 * float(np.ptp(area[:, 0], axis=0).max()))


def _drop_lifted(samples, fps, area):
    """Forget floor positions far outside the driven area, and just before and after."""
    hull, margin = area
    near = .5 * fps
    outside = [row['frame'] for row in samples if row['observed'] and row['world'] is not None
               and cv2.pointPolygonTest(hull, tuple(map(float, row['world'])), True) < -margin]
    if not outside:
        return
    for row in samples:
        k = bisect_left(outside, row['frame'])
        if any(abs(row['frame'] - frame) <= near for frame in outside[max(0, k - 1):k + 1]):
            row['world'] = None


def _measure(samples, fps, calibrated):
    window = deque(maxlen=5)
    speeds = []
    distance = 0.0
    for row in samples:
        frame, point = row['frame'], row['world']
        row['speed'] = None
        if not calibrated or not row['observed'] or point is None:
            window.clear()
            continue
        if window and (frame != window[-1][0] + 1 or row.get('state') == 'corrected'):
            window.clear()
        if window:
            distance += math.dist(point, window[-1][1])
        window.append((frame, point))
        first, origin = window[0]
        if frame > first:
            row['speed'] = math.dist(point, origin) * fps / (frame - first) * 3.6
            speeds.append(row['speed'])
    return speeds, distance


def matrix_for(cal: Calibration) -> np.ndarray:
    points = np.array(cal.points, dtype=np.float32)
    if not cv2.isContourConvex(points) or abs(cv2.contourArea(points)) < 4:
        raise ValueError('Select four distinct corners around a rectangle, in order.')
    transform = HomographyTransform(resolution=100)
    transform.image_points = cal.points
    ok, message = transform.compute(RectangleSpec(cal.width, cal.height))
    if not ok:
        raise ValueError(message)
    return transform.matrix


def analyse(result: dict, cal: Calibration | None, plane: TrackPlane | None = None,
            *, timing: TimingLine | None = None) -> dict:
    """Compute speed and distance from contiguous observations only."""
    # Copy the records we annotate. A failed projection can retry on the raw samples.
    output = dict(result, cars=[dict(car, samples=[row.copy() for row in car['samples']])
                                for car in result['cars']])
    fps = result['video']['fps']
    matrix = matrix_for(cal) if cal else None
    line = cal or timing
    finish = plane.finish if plane else line.finish if line else []
    if timing and not cal:
        output['timing'] = timing.model_dump()
    def project(row, frame):
        if plane:
            return plane.world((row['x'], row['y']), frame)
        if matrix is None:
            return None
        vec = matrix @ np.array([row['x'], row['y'], 1.0])
        if abs(vec[2]) < 1e-9:
            return None
        point = vec[:2] / vec[2] / 100  # Homography uses 100 pixels per metre.
        return point.tolist() if np.all(np.isfinite(point)) else None
    for car in output['cars']:
        _place(car['samples'], project)
        laps = []
        if len(finish) == 2:
            detector = LapDetector(*finish)
            laps = detector.detect_session_laps(car['samples'], fps, world=plane is not None)
        car['laps'] = [asdict(lap) for lap in laps]
    area = _driven_area(output['cars']) if cal else None
    for car in output['cars']:
        if area:
            _drop_lifted(car['samples'], fps, area)
        speeds, distance = _measure(car['samples'], fps, cal is not None)
        acceleration(car['samples'], fps)
        best = min(car['laps'], key=lambda lap: lap['lap_time'], default=None)
        car['stats'] = dict(top_speed=max(speeds) if speeds else None,
                            best_lap_number=best['lap_number'] if best else None,
                            best_lap_time=best['lap_time'] if best else None,
                            best_lap_estimated=best['estimated'] if best else None,
                            average_speed=float(np.mean(speeds)) if speeds else None,
                            measured_distance=distance if cal else None,
                            observed_fraction=sum(s['observed'] for s in car['samples']) / max(1, len(car['samples'])))
    output['chrono'] = analyse_race(output['cars'], fps)
    output['calibration'] = cal.model_dump() if cal else None
    return output
