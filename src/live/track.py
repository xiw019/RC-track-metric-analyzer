"""Temporary floor calibration and view checks for one live camera."""

from dataclasses import dataclass
import secrets

import cv2
import numpy as np

from ..core.grid_detection import detect_grid, grid_attempts
from ..core.tile_fit import camera_pixels, fit_tiles
from ..core.track_limits import detect_limits
from ..core.track_features import fingerprint


@dataclass
class Plane:
    matrix: np.ndarray
    lens: dict | None
    corners: np.ndarray


def _edges(frame):
    small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    return cv2.Canny(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 28, 72)


class ViewCheck:
    """Require persistent loss of fixed edges, allowing moving cars and brief occlusions."""

    def __init__(self, frame, polygon):
        edges = _edges(frame)
        mask = np.zeros_like(edges)
        scale = np.array(edges.shape[::-1]) / frame.shape[1::-1]
        cv2.fillPoly(mask, [np.int32(polygon * scale)], 255)
        self.reference = np.nonzero(edges & mask)
        if len(self.reference[0]) < 100:
            raise ValueError('Too few fixed edges to monitor the track.')
        self.misses = 0
        self.next = None

    def matches(self, frame):
        edges = cv2.dilate(_edges(frame), np.ones((3, 3), np.uint8))
        return np.count_nonzero(edges[self.reference]) >= .58 * len(self.reference[0])

    def anchors(self):
        y, x = self.reference
        return np.column_stack((y, x))[::max(1, len(y) // 512)].tolist()

    def finish_edges(self, finish):
        """Keep nearby edge locations so a new rail can invalidate a saved gate."""
        band = np.zeros((180, 320), np.uint8)
        a, b = np.rint(np.float64(finish) / 4).astype(np.int32)
        cv2.line(band, tuple(a), tuple(b), 1, thickness=24)
        y, x = self.reference
        return np.column_stack((y, x))[band[y, x] != 0].tolist()

    def same_view(self, anchors, finish=None, nearby=None):
        # Reuse requires much closer agreement than the obstruction alarm.
        if not anchors:
            return False
        edges = np.zeros((180, 320), np.uint8)
        edges[self.reference] = 1
        y, x = np.int32(anchors).T
        kernel = np.ones((3, 3), np.uint8)
        if len(y) < 100 or np.mean(cv2.dilate(edges, kernel)[y, x]) < .92:
            return False
        if nearby is None:
            return True
        current = self.finish_edges(finish)
        if not current or not nearby:
            return False
        previous = np.zeros_like(edges)
        previous[tuple(np.int32(nearby).T)] = 1
        return (np.mean(cv2.dilate(previous, kernel)[tuple(np.int32(current).T)]) >= .92
                and np.mean(cv2.dilate(edges, kernel)[tuple(np.int32(nearby).T)]) >= .92)

    def lost(self, seconds, frame, *, guided=False):
        if self.next is not None and self.next - .5 <= seconds < self.next:
            return False
        self.misses = 0 if self.matches(frame) else self.misses + 1
        # Catch shifts before motion can confirm a new vehicle. Confirm loss
        # over the original interval so a passing obstruction can still clear.
        self.next = seconds + (.1 if guided and not self.misses else .5)
        return self.misses >= 3


class TrackMap:
    """Keep the reference JPEG separate from changing positions and timing data."""

    def __init__(self, frame, plane, limits):
        self.id = secrets.token_hex(12)
        self.lens = plane.lens
        boundary = np.float64(limits.outer if limits else plane.corners)
        pixels = camera_pixels(boundary, np.linalg.inv(plane.matrix), plane.lens)
        height, width = frame.shape[:2]
        hull = cv2.convexHull(np.float32(pixels))
        _, clipped = cv2.intersectConvexConvex(hull, np.float32(
            [[0, 0], [width, 0], [width, height], [0, height]]))
        if clipped is None or cv2.contourArea(clipped) < .04 * height * width:
            raise ValueError('Too little of the track is visible.')
        self.check = ViewCheck(frame, clipped)
        area = cv2.approxPolyDP(clipped, 3., True).reshape(-1, 2)
        self.area = area.clip(0, [width, height]).tolist() if limits and 3 <= len(area) <= 40 else []
        # A tile grid provides a scale, never the driving boundary by itself.
        low = boundary.min(0) - (.12 if limits else 1.)
        span = boundary.max(0) - low + (.12 if limits else 1.)
        if not np.isfinite(span).all() or span.max() > 45 or span.min() < 1:
            raise ValueError('Invalid track extent.')
        self.ppm = float(min(800 / span[0], 500 / span[1]))
        self.width, self.height = map(int, np.ceil(span * self.ppm))
        transform = np.array([[self.ppm, 0, -low[0] * self.ppm],
                              [0, self.ppm, -low[1] * self.ppm], [0, 0, 1]])
        self.matrix = transform @ plane.matrix
        if self.lens:
            frame = cv2.undistort(frame, np.float64(self.lens['K']), np.float64(self.lens['D']))
        overhead = cv2.warpPerspective(frame, self.matrix, (self.width, self.height))
        ok, jpg = cv2.imencode('.jpg', overhead, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise ValueError('Cannot render the track.')
        self.jpeg = jpg.tobytes()
        self.features = None
        self.registration = None
        self.reviewed = False

    def extract_features(self):
        image = cv2.imdecode(np.frombuffer(self.jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.features = fingerprint(image, self.ppm)

    def observation(self, area, finish):
        def metres(points):
            return (np.float64(self.project(points)) / self.ppm).tolist()
        return dict(features=self.features, outer=metres(area), holes=[], finish=metres(finish))

    def camera_line(self, points):
        if len(points) != 2:
            return []
        return self._to_camera(np.float64(points) * self.ppm)

    def _to_camera(self, pixels):
        return camera_pixels(pixels, np.linalg.inv(self.matrix), self.lens).tolist()

    def finish_pixels(self, points):
        """Convert two overhead image pixels to the original camera frame."""
        if len(points) != 2 or not all(0 <= x < self.width and 0 <= y < self.height for x, y in points):
            return []
        try:
            return self._to_camera(np.float64(points))
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            return []

    def geometry(self, area, finish):
        return dict(id=self.id, ppm=self.ppm, registration=self.registration, matrix=self.matrix.tolist(), lens=self.lens,
                    width=self.width, height=self.height, area=self.project(area), finish=self.project(finish))

    def project(self, points):
        if not points:
            return []
        xy = np.float64(points).reshape(-1, 1, 2)
        if self.lens:
            k = np.float64(self.lens['K'])
            xy = cv2.undistortPoints(xy, k, np.float64(self.lens['D']), P=k)
        return cv2.perspectiveTransform(xy, self.matrix)[:, 0].round(2).tolist()

    def describe(self, status):
        positions = {}
        for car in status['cars']:
            if car['position'] and car['position']['observed']:
                positions[str(car['id'])] = car['position']['bbox']
        for item in status.get('choices', []):
            positions[item['token']] = item['bbox']
        points = self.project([(x + w / 2, y + h / 2) for x, y, w, h in positions.values()])
        trails = {}
        for car in status['cars']:
            recent = car.get('trail')
            if recent and car['position'] and car['position']['observed']:
                xy = self.project([p for t, p in recent])
                trails[str(car['id'])] = xy
                if len(xy) > 1:
                    elapsed = recent[-1][0] - recent[-2][0]
                    if 0 < elapsed < .25:
                        car['speed'] = round(float(np.linalg.norm(np.subtract(xy[-1], xy[-2])))
                                             / self.ppm / elapsed * 3.6, 2)
        return dict(state='ready', id=self.id, reviewed=self.reviewed, width=self.width, height=self.height,
                    ppm=self.ppm, positions=dict(zip(positions, points)), trails=trails,
                    finish=self.project(status['finish']))


def scan_track(frame, cancel):
    for image, pattern in grid_attempts([frame], cancel=cancel):
        grid = detect_grid(image, dotted=pattern, cancel=cancel)
        if not grid or cancel.is_set():
            continue
        points = grid['tile_points']
        try:
            matrix, lens, fit = fit_tiles(points, frame.shape[1::-1])
            corners = np.delete(np.float64(points), fit['rejected'], axis=0)[:, 2:] * .5
            plane = Plane(matrix, lens, corners)
            return TrackMap(frame, plane, detect_limits(frame, plane))
        except (ValueError, np.linalg.LinAlgError):
            continue
    return None
