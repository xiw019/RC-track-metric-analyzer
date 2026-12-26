"""Optional track limits. Store metres so a new replay crop cannot move a mask."""
from __future__ import annotations

from typing import Annotated, Callable

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .bird import TrackPlane

Coordinate = Annotated[float, Field(strict=True, ge=-1e5, le=1e5)]
Point = tuple[Coordinate, Coordinate]
Ring = Annotated[list[Point], Field(min_length=3, max_length=128)]


def _edges(ring):
    return zip(ring, ring[1:] + ring[:1])


def _turn(a, b, c):
    return (b[0]-a[0]) * (c[1]-a[1]) - (b[1]-a[1]) * (c[0]-a[0])


def _intersect(a, b, c, d):
    # Bounding boxes also distinguish disjoint collinear segments.
    for i in (0, 1):
        if max(a[i], b[i]) < min(c[i], d[i]) or max(c[i], d[i]) < min(a[i], b[i]):
            return False
    return _turn(a, b, c) * _turn(a, b, d) <= 0 and _turn(c, d, a) * _turn(c, d, b) <= 0


def _validate_ring(ring):
    if len(set(ring)) != len(ring) or cv2.contourArea(np.float32(ring)) < 1e-4:
        raise ValueError('Mark distinct points around an area.')
    edges = list(_edges(ring))
    for i, (a, b) in enumerate(edges):
        prev = ring[i-1]
        if _turn(prev, a, b) == 0 and sum((prev[j]-a[j])*(b[j]-a[j]) for j in (0, 1)) > 0:
            raise ValueError('Edges cannot double back.')
        for j in range(i+2, len(edges)):
            if not i and j == len(edges)-1:
                continue  # last edge ends at the first
            if _intersect(a, b, *edges[j]):
                raise ValueError('A track outline cannot cross itself.')


def islands_overlap(ring: Ring, other: Ring) -> bool:
    """Published maps require disjoint exclusions, including their boundaries."""
    return (cv2.pointPolygonTest(np.float32(ring), other[0], False) >= 0 or
            cv2.pointPolygonTest(np.float32(other), ring[0], False) >= 0 or
            any(_intersect(a, b, c, d) for a, b in _edges(ring) for c, d in _edges(other)))


class DriveMask(BaseModel):
    """One outer boundary, then any number of excluded islands inside it."""
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    outer: list[Point] = Field(default_factory=list, max_length=128)
    holes: list[Ring] = Field(default_factory=list, max_length=16)

    @model_validator(mode='after')
    def validate_geometry(self):
        if not self.outer:
            if self.holes:
                raise ValueError('Draw the outside of the track first.')
            return self
        if len(self.outer) < 3:
            raise ValueError('Use at least three points for the boundary.')
        if len(self.outer) + sum(map(len, self.holes)) > 512:
            raise ValueError('Use at most 512 points for the whole mask.')
        _validate_ring(self.outer)
        contour = np.float32(self.outer)
        for hole in self.holes:
            _validate_ring(hole)
            # Checking vertices alone misses segments across a concave border.
            if (cv2.pointPolygonTest(contour, hole[0], False) <= 0 or
                    any(_intersect(a, b, c, d)
                        for a, b in _edges(hole) for c, d in _edges(self.outer))):
                raise ValueError('Draw each exclusion inside the track boundary.')
        return self


def mask_origin(plane: TrackPlane, bird: dict) -> list[float]:
    """Convert BEV pixels by adding this offset to pixel / ppm, as in TrackPlane.render."""
    grid_anchor = np.zeros(2) if plane.fit else plane.corners[0]
    return (grid_anchor - np.asarray(bird['gridOrigin']) / bird['ppm']).tolist()


def drive_guard(plane: TrackPlane | None, mask: DriveMask | dict | None
                ) -> Callable[[Point, int], bool] | None:
    """Return a camera-space predicate, or None when no mask is configured."""
    if plane is None or mask is None:
        return None
    if isinstance(mask, dict):
        mask = DriveMask.model_validate(mask)
    if not mask.outer:
        return None
    outside = np.float32(mask.outer)
    exclusions = [np.float32(hole) for hole in mask.holes]

    def allowed(point: Point, frame: int) -> bool:
        # Do not reject reliable image tracks when registration is unavailable.
        # world() already handles lens correction, camera motion and fixed video.
        world = plane.world(point, frame)
        if world is None:
            # On a registered frame such a point is above the horizon: a wall, a light or a person.
            return not plane.registered(frame)
        xy = tuple(map(float, world))
        return (cv2.pointPolygonTest(outside, xy, False) >= 0 and
                all(cv2.pointPolygonTest(hole, xy, False) < 0 for hole in exclusions))

    return allowed
