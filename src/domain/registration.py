"""Manual alignment from one calibrated floor to one immutable metric map."""

from dataclasses import dataclass
from math import atan2, cos, dist, isfinite, sin, sqrt

from .track_library import Point


@dataclass(frozen=True, slots=True)
class Landmark:
    local: Point
    target: Point


@dataclass(frozen=True, slots=True)
class Alignment:
    angle_rad: float
    translation_m: Point
    scale_ratio: float
    fit_errors_m: tuple[float, ...]
    check_errors_m: tuple[float, ...]
    support_m: tuple[Point, ...]

    def project(self, point: Point) -> Point:
        return _project(point, self.angle_rad, self.translation_m)


def _project(point: Point, angle: float, offset: Point) -> Point:
    x, y = point
    c, s = cos(angle), sin(angle)
    return c*x - s*y + offset[0], s*x + c*y + offset[1]


@dataclass(frozen=True, slots=True)
class Registration:
    """A manual decision scoped to one camera interval and one map revision."""

    id: str
    session_id: str
    revision_id: str
    video_id: str
    asset_id: str
    interval: tuple[int, int]
    source_key: str
    plane_key: str
    reference: int
    anchors: tuple[Landmark, ...]
    checks: tuple[Landmark, ...]
    alignment: Alignment
    method: str = 'manual'


def _hull(points: list[Point]) -> tuple[Point, ...]:
    """Measured support in the map frame. It does not certify accuracy inside the hull."""
    def chain(sequence):
        edge = []
        for x, y in sequence:
            while len(edge) >= 2:
                a, b = edge[-2:]
                if (b[0]-a[0])*(y-a[1]) > (b[1]-a[1])*(x-a[0]):
                    break
                edge.pop()
            edge.append((x, y))
        return edge[:-1]
    ordered = sorted(points)
    return tuple(chain(ordered) + chain(reversed(ordered)))


def fit_alignment(anchors: tuple[Landmark, ...], checks: tuple[Landmark, ...]) -> Alignment:
    """Fit a proper rigid transform. Withheld points contribute only to diagnostics."""
    if len(anchors) < 3 or not checks:
        raise ValueError('Use three landmarks and a separate check point.')
    pairs = anchors + checks
    for points in ([p.local for p in pairs], [p.target for p in pairs]):
        if any(not isfinite(v) for point in points for v in point) or len(set(points)) != len(points):
            raise ValueError('Choose distinct ground points in both views.')

    n = len(anchors)
    x, y, u, v = (sum(axis) / n for axis in zip(*(p.local + p.target for p in anchors)))
    xx = xy = yx = yy = local = target = 0.
    for pair in anchors:
        a, b = pair.local[0] - x, pair.local[1] - y
        d, e = pair.target[0] - u, pair.target[1] - v
        xx += a*d
        xy += a*e
        yx += b*d
        yy += b*e
        local += a*a + b*b
        target += d*d + e*e
    # The signed covariance rejects reflections and a nearly singular fit.
    if xx*yy - xy*yx <= 1e-8 * local * target:
        raise ValueError('Spread the points across the track and check their order.')
    angle = atan2(xy - yx, xx + yy)
    c, s = cos(angle), sin(angle)
    offset = u - c*x + s*y, v - s*x - c*y

    def errors(items):
        return tuple(dist(_project(p.local, angle, offset), p.target) for p in items)

    return Alignment(angle, offset, sqrt(target/local), errors(anchors), errors(checks),
                     _hull([p.target for p in anchors]))
