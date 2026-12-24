"""Register to a reference frame, rectify the ground, and measure along-track acceleration."""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import cv2
import numpy as np

from .track_alignment import align_frames
from .tile_fit import camera_pixels, fit_tiles

THRESHOLD = 1.5  # m/s², dead band for jitter
GRAVITY = 9.80665  # m/s²
MIN_G_SPEED = .35  # m/s, headings near rest are dominated by pixel jitter
CACHE_VERSION = 3


def read_optional(path):
    return json.loads(path.read_text(encoding='utf8')) if path.is_file() else None


def file_key(video):
    stat = video.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:24]


def atomic_bytes(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        handle.write(data)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def extra_finish_frame(reference, frame_range, finish_frame):
    """Only a line marked outside the registered range can require extra alignment."""
    if finish_frame is None or finish_frame == reference or frame_range is None:
        return None
    return None if frame_range[0] <= finish_frame <= frame_range[1] else finish_frame


def motion(path, folder, reference, anchors, frame_range, finish_frame):
    finish_frame = extra_finish_frame(reference, frame_range, finish_frame)
    tag = _key([CACHE_VERSION, file_key(path), reference, anchors, frame_range, finish_frame])
    cache = folder / 'alignment.npz'
    if cache.exists():
        try:
            with cache.open('rb') as handle, np.load(handle, allow_pickle=False) as f:
                if f['key'].item() == tag:
                    return f['matrices'], f['ok']
        except (OSError, EOFError, BadZipFile, KeyError, ValueError, TypeError):
            pass
    matrices, ok = align_frames(path, reference, anchors, frame_range=frame_range, finish_frame=finish_frame)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as handle:
        tmp = Path(handle.name)
        np.savez_compressed(handle, key=tag, matrices=matrices, ok=ok)
    tmp.replace(cache)
    return matrices, ok


def _project(matrix, point):
    v = matrix @ (point[0], point[1], 1.)
    if v[2] <= 1e-8 or not np.isfinite(v).all():
        return None
    return (v[:2] / v[2]).tolist()


def _rectify(points, lens):
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if lens is None:
        return pts
    k, d = np.array(lens['K'], float), np.array(lens['D'], float)
    return cv2.undistortPoints(pts[:, None, :], k, d, P=k).reshape(-1, 2)


@dataclass(frozen=True, slots=True)
class ProjectionInputs:
    """The lens and matching floor grid used by one camera projection."""

    lens: dict | None
    grid: dict | None

    @classmethod
    def read(cls, video, folder, use_grid):
        lens = read_optional(folder / 'lens.json')
        grid = read_optional(folder / 'floor.json') if use_grid else None
        return cls(lens, grid if grid and grid['file'] == file_key(video) else None)


class FloorProjection:
    """Reference image geometry, independent of the replay crop and camera motion."""
    def __init__(self, video, folder, cal, manual_matrix, *, inputs: ProjectionInputs | None = None):
        self.video, self.folder = video, folder
        if inputs is None:
            inputs = ProjectionInputs.read(video, folder, cal.use_grid)
        self.lens, self.grid = inputs.lens, inputs.grid
        self.reference = 0 if self.grid else cal.reference
        self.fit = None
        marks = self.grid.get('intersections') if self.grid else cal.tile_points
        if self.grid:
            anchors = self.grid['pixels']
            dest = np.float64(self.grid['tiles']) * .5
            self.bounds = np.array(self.grid['shape']) * .5
        else:
            anchors = cal.points
            dest = cv2.perspectiveTransform(np.float64(anchors)[:, None, :], manual_matrix)[:, 0, :] / 100.
            self.bounds = None
        if marks:
            cap = cv2.VideoCapture(str(video))
            try:
                size = tuple(int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
            finally:
                cap.release()
            matrix, self.lens, self.fit = fit_tiles(marks, size, self.lens)
            # The cached fit must not be normalized in place.
            self.matrix = matrix.copy()
            # A mistyped tile index must not enlarge the entire overhead view.
            accepted = np.delete(np.float64(marks), self.fit['rejected'], axis=0)
            source = _rectify(accepted[:,:2], self.lens)
            self.corners = accepted[:,2:] * .5
        else:
            source = _rectify(anchors, self.lens)
            self.corners = dest
            self.matrix = cv2.findHomography(source, dest, 0)[0]
        if self.matrix is None or not np.isfinite(self.matrix).all():
            raise ValueError('Could not map the track. Recalibrate using a larger rectangle.')
        z = self.matrix[2] @ (*source.mean(axis=0), 1.)
        if abs(z) < 1.e-9:
            raise ValueError('The projection is too close to the horizon. Recalibrate the track.')
        self.matrix /= z
        self.plane_key = _key([file_key(video), self.reference, self.matrix.tolist(), self.lens])

    def reference_pixels(self, positions):
        if not positions:
            return []
        inverse = np.linalg.inv(self.matrix)
        if any(_project(inverse, p) is None for p in positions):
            raise ValueError('Choose endpoints on the visible track.')
        pixels = camera_pixels(positions, inverse, self.lens)
        # Outside the usable lens area, distortion can fold back onto the image.
        for requested, point in zip(positions, _rectify(pixels, self.lens)):
            floor = _project(self.matrix, point)
            if floor is None or math.dist(floor, requested) > .01:
                raise ValueError('Choose endpoints inside the visible track or use the camera view.')
        return pixels.tolist()


class GroundMotion:
    """Map observations into metres without opening or rendering a video."""

    def __init__(self, matrix, lens, transforms, ok, cal):
        self.matrix, self.lens = matrix, lens
        self.transforms, self.ok = transforms, ok
        # In a textureless, fixed-camera clip only the original calibration is available.
        # Never replace isolated registration failures with identity transforms.
        self.fixed = len(self.ok) > 1 and int(self.ok.sum()) == 1
        self.finish = [self.world(p, cal.finish_reference) for p in cal.finish]
        if any(p is None for p in self.finish):
            self.finish = []

    def world(self, point, frame):
        if not 0 <= frame < len(self.ok) or (not self.fixed and not self.ok[frame]):
            return None
        ref = _project(self.transforms[frame], point)
        if ref is None:
            return None
        pos = _project(self.matrix, _rectify([ref], self.lens)[0] if self.lens else ref)
        if pos is None or max(map(abs, pos)) > 1e5:
            return None
        return pos


class TrackPlane(FloorProjection):
    def __init__(self, video, folder, cal, manual_matrix, *, frame_range=None, inputs=None):
        super().__init__(video, folder, cal, manual_matrix, inputs=inputs)
        transforms, ok = motion(video, folder, self.reference, cal.points, frame_range,
                                cal.finish_reference if cal.finish else None)
        self.first, self.last = frame_range or (0, len(ok)-1)
        self.in_range = ok[self.first:self.last+1]
        self.ground = GroundMotion(self.matrix, self.lens, transforms, ok, cal)
        self.finish = self.ground.finish

    def world(self, point, frame):
        return self.ground.world(point, frame)

    def _viewport(self, cars, boundary=()):
        if self.bounds is not None:
            low, high = np.zeros(2), self.bounds.copy()
            margin = .022 * max(high)
        else:
            low, high = self.corners.min(axis=0), self.corners.max(axis=0)
            measured = [s['world'] for c in cars for s in c['samples']
                        if s['observed'] and s['world'] is not None]
            if measured:
                points = np.asarray(measured)
                a, b = np.percentile(points, [1, 99], axis=0)
                pad = np.maximum(b-a, high-low)*.25
                low = np.minimum(low, np.maximum(points.min(axis=0), a-pad))
                high = np.maximum(high, np.minimum(points.max(axis=0), b+pad))
            margin = .085 * max(high-low)
        if boundary:
            limits = np.asarray(boundary)
            low = np.minimum(low, limits.min(axis=0))
            high = np.maximum(high, limits.max(axis=0))
        span = high - low + 2 * margin
        span = np.maximum(span, span.max() * .34)
        ppm = min(1680 / span[0], 1152 / span[1])
        start = (high + low - span) / 2
        dims = tuple(int(math.ceil(x)) for x in span * ppm)
        return start, float(ppm), dims

    def _background(self, start, ppm, dims):
        # Robust middle of three widely separated, registered real frames.
        # A moving car should not appear twice under the live position marker.
        available = np.flatnonzero(self.in_range) + self.first
        if not len(available):
            available = [self.reference]
        frames = sorted({self.reference, *(int(available[int(f * (len(available)-1))]) for f in (.38, .81))})
        cap = cv2.VideoCapture(str(self.video))
        stack = []
        scale = np.array([[ppm, 0, -ppm*start[0]], [0, ppm, -ppm*start[1]], [0, 0, 1.]])
        warp = scale @ self.matrix
        try:
            for i in frames:
                if i:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, image = cap.read()
                if not ok:
                    continue
                if self.lens:
                    h, w = image.shape[:2]
                    if (w,h) != (self.lens['width'],self.lens['height']):
                        raise ValueError('The calibration and track videos must have the same resolution.')
                    image = cv2.warpPerspective(image, self.ground.transforms[i], (w,h))
                    image = cv2.undistort(image, np.array(self.lens['K'], float),
                                          np.array(self.lens['D'], float))
                stack.append(cv2.warpPerspective(image, warp if self.lens else warp @ self.ground.transforms[i],
                                                 dims, borderValue=(26, 21, 16)))
        finally:
            cap.release()
        if not stack:
            raise ValueError('Could not read the reference frame for the overhead view.')
        if len(stack) == 3:
            a,b,c = stack
            return np.maximum(np.minimum(a,b), np.minimum(np.maximum(a,b),c))
        return stack[frames.index(self.reference)] if len(stack) == len(frames) else stack[0]

    def render(self, output, video_id, *, boundary=()):
        start, ppm, (w,h) = self._viewport(output['cars'], boundary)
        def px(p):
            return np.round((np.asarray(p) - start) * ppm, 3).tolist()
        for car in output['cars']:
            for row in car['samples']:
                row['bev'] = None
                if row['observed'] and row['world'] is not None:
                    x,y = px(row['world'])
                    if 0 <= x < w and 0 <= y < h:
                        row['bev'] = [x,y]
        key = _key([CACHE_VERSION, file_key(self.video), self.reference, self.matrix.tolist(),
                    self.lens, start.tolist(), ppm, w,h,
                    (self.folder/'alignment.npz').stat().st_mtime_ns])
        image = self.folder / f'bird-{key}.jpg'
        if not image.is_file():
            jpg = self._background(start, ppm, (w,h))
            ok, data = cv2.imencode('.jpg', jpg, [cv2.IMWRITE_JPEG_QUALITY, 94])
            if not ok:
                raise ValueError('Could not save the overhead view.')
            atomic_bytes(image, data)
            for old in sorted(self.folder.glob('bird-*.jpg'), key=lambda p:p.stat().st_mtime_ns)[:-3]:
                try:
                    old.unlink(missing_ok=True)
                except OSError:
                    pass
        source = 'Floor tile grid' if self.grid or self.fit else 'Manual four-point calibration'
        output['bird'] = dict(image=f'/api/videos/{video_id}/bird/{key}.jpg', width=w, height=h,
                              planeKey=self.plane_key,
                              gridOrigin=px([0., 0.] if self.grid or self.fit else self.corners[0]),
                              fit=self.fit,
                              ppm=ppm, finish=[px(p) for p in self.finish], reference=self.reference,
                              aligned=int(self.in_range.sum()), total=len(self.in_range), source=source, fixed=self.ground.fixed,
                              rectified=bool(self.lens), threshold=THRESHOLD)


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
