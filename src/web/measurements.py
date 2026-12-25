"""Calibration, measured motion and lap timing for a recorded session."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict

import cv2
import numpy as np

from ..core.bird import GroundMotion, TrackPlane, acceleration
from ..core.chrono import analyse_race
from ..core.lap_detector import LapDetector
from .schemas import Calibration, TimingLine

PIXELS_PER_METRE = 100


def _measure(samples, fps, project, calibrated):
    window = deque(maxlen=5)
    speeds = []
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
    """Center the reference rectangle on the 20 × 30 metre overhead canvas."""
    points = np.array(cal.points, dtype=np.float32)
    if not cv2.isContourConvex(points) or abs(cv2.contourArea(points)) < 4:
        raise ValueError('Select four distinct corners around a rectangle, in order.')
    width, height = cal.width * PIXELS_PER_METRE, cal.height * PIXELS_PER_METRE
    x, y = (20 * PIXELS_PER_METRE - width) / 2, (30 * PIXELS_PER_METRE - height) / 2
    corners = np.float32([(x, y), (x + width, y), (x + width, y + height), (x, y + height)])
    matrix = cv2.getPerspectiveTransform(points, corners)
    try:
        np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        raise ValueError('Homography matrix is singular. Check that points are not collinear.') from None
    return matrix


def _projector(cal: Calibration | None, plane):
    if plane:
        return lambda row, frame: plane.world((row['x'], row['y']), frame)
    if cal is None:
        return lambda row, frame: None
    matrix = matrix_for(cal)

    def project(row, frame):
        vec = matrix @ np.array([row['x'], row['y'], 1.0])
        if abs(vec[2]) < 1e-9:
            return None
        point = vec[:2] / vec[2] / PIXELS_PER_METRE
        return point.tolist() if np.all(np.isfinite(point)) else None
    return project


def measure_samples(samples, fps, cal: Calibration | None, plane=None):
    """Annotate world positions and speeds in place, for a whole track or one stretch of it."""
    return _measure(samples, fps, _projector(cal, plane), cal is not None)


def analyse(result: dict, cal: Calibration | None, plane: TrackPlane | GroundMotion | None = None,
            *, timing: TimingLine | None = None) -> dict:
    """Compute speed and distance from contiguous observations only."""
    # Copy the records we annotate. A failed projection can retry on the raw samples.
    output = dict(result, cars=[dict(car, samples=[row.copy() for row in car['samples']])
                                for car in result['cars']])
    fps = result['video']['fps']
    project = _projector(cal, plane)
    line = cal or timing
    finish = plane.finish if plane else line.finish if line else []
    if timing and not cal:
        output['timing'] = timing.model_dump()
    for car in output['cars']:
        speeds, distance = _measure(car['samples'], fps, project, cal is not None)
        laps = []
        acceleration(car['samples'], fps)
        if len(finish) == 2:
            detector = LapDetector(*finish)
            laps = detector.detect_session_laps(car['samples'], fps, world=plane is not None)
        best = min(laps, key=lambda lap: lap.lap_time, default=None)
        car['laps'] = [asdict(lap) for lap in laps]
        car['stats'] = dict(top_speed=max(speeds) if speeds else None,
                            best_lap_number=best.lap_number if best else None,
                            best_lap_time=best.lap_time if best else None,
                            best_lap_estimated=best.estimated if best else None,
                            average_speed=float(np.mean(speeds)) if speeds else None,
                            measured_distance=distance if cal else None,
                            observed_fraction=sum(s['observed'] for s in car['samples']) / max(1, len(car['samples'])))
    output['chrono'] = analyse_race(output['cars'], fps)
    output['calibration'] = cal.model_dump() if cal else None
    return output
