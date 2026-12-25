"""Calibration, measured motion and lap timing for a recorded session."""
from __future__ import annotations

from dataclasses import asdict
import math

import cv2
import numpy as np

from ..analysis import metrics
from ..analysis.timing import default_finish, session_laps
from ..core.bird import GroundMotion, TrackPlane
from .schemas import Calibration, TimingLine

PIXELS_PER_METRE = 100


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
    return metrics.measure(samples, fps, _projector(cal, plane), cal is not None)


def _default_finish(cars, fps, world):
    """The line the system chooses when the driver placed none, on the car with the most positions."""
    def measured(car):
        return [row for row in car['samples'] if row['observed'] and (not world or row.get('world') is not None)]
    rows = max(map(measured, cars), key=len, default=[])
    boxes = [max(row['bbox'][2:]) for row in rows if row.get('bbox')]
    if len(rows) < 2 or not boxes:
        return None
    size = float(np.median(boxes))
    if world:
        # Metres per pixel along the path turn the size of the box into metres.
        steps = [(math.dist(a['world'], b['world']), math.dist((a['x'], a['y']), (b['x'], b['y'])))
                 for a, b in zip(rows, rows[1:])]
        scale = [metres / pixels for metres, pixels in steps if pixels > 1]
        if not scale:
            return None
        size *= float(np.median(scale))
    path = [(row['frame'], row['world'] if world else (row['x'], row['y'])) for row in rows]
    return default_finish(path, size, gap=max(1., .25 * fps))


def analyse(result: dict, cal: Calibration | None, plane: TrackPlane | GroundMotion | None = None,
            *, timing: TimingLine | None = None) -> dict:
    """Compute speed and distance from contiguous observations only.

    output['finish'] names the line that timed the laps. line is in camera pixels on
    frame, world in floor metres when a plane measured the laps. When the driver
    placed none, the system chooses one with timing.default_finish and default is true.
    """
    # Copy the records we annotate. A failed projection can retry on the raw samples.
    output = dict(result, cars=[dict(car, samples=[row.copy() for row in car['samples']])
                                for car in result['cars']])
    fps = result['video']['fps']
    project = _projector(cal, plane)
    line = cal or timing
    finish = plane.finish if plane else line.finish if line else []
    if timing and not cal:
        output['timing'] = timing.model_dump()
    distances = {} if cal else None
    for car in output['cars']:
        distance = metrics.measure(car['samples'], fps, project, cal is not None)
        if cal:
            distances[car['id']] = distance
        metrics.acceleration(car['samples'], fps)
    drawn = bool(line and len(line.finish) == 2)
    output['finish'] = dict(placed=drawn, default=False, line=list(line.finish) if drawn else None,
                            frame=line.finish_reference if drawn else None,
                            world=list(finish) if plane and len(finish) == 2 else None)
    chosen = None if drawn else _default_finish(output['cars'], fps, plane is not None)
    if chosen:
        finish = chosen['line']
        pixels = finish
        if plane:
            try:
                pixels = plane.reference_pixels(finish)
            except (ValueError, np.linalg.LinAlgError, cv2.error):
                # The overhead view can still show a line that the camera view cannot.
                pixels = None
        output['finish'] = dict(placed=True, default=True, line=pixels,
                                frame=(cal.reference if plane else round(chosen['at'])) if pixels else None,
                                world=finish if plane else None)
    for car in output['cars']:
        laps = session_laps(car['samples'], fps, finish, world=plane is not None) if len(finish) == 2 else []
        car['laps'] = [asdict(lap) for lap in laps]
    output['chrono'] = metrics.analyse_race(output['cars'], fps, distances)
    for car in output['cars']:
        summary = car['summary'] = output['chrono']['cars'][str(car['id'])].pop('summary')
        best = min(car['laps'], key=lambda lap: lap['lap_time'], default=None)
        speeds = [row['speed'] for row in car['samples'] if row['speed'] is not None]
        # Read by the current desk. The stored record is car['summary'].
        car['stats'] = dict(top_speed=max(speeds) if speeds else None,
                            best_lap_number=best['lap_number'] if best else None,
                            best_lap_time=best['lap_time'] if best else None,
                            best_lap_estimated=best['estimated'] if best else None,
                            average_speed=summary['average_speed'],
                            measured_distance=summary['distance'],
                            observed_fraction=summary['observed'])
    output['calibration'] = cal.model_dump() if cal else None
    return output
