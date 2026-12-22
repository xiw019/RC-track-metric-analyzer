"""Shared foreground observations for tracking and reacquisition."""
from __future__ import annotations

from dataclasses import dataclass, field
from threading import local

import cv2
import numpy as np

from .hybrid_tracker import BBox, Point
from .reid import describe_box


@dataclass
class Region:
    point: Point
    box: BBox
    area: int
    contrast: float
    paint: Point
    split: bool = False
    vector: np.ndarray | None = field(default=None, repr=False, compare=False)
    size: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        self.size = max(self.box[2:])

    def embedding(self, image, gain):
        # A region lives for one frame. Several rules may ask for its vector.
        if self.vector is None:
            self.vector = describe_box(image, gain, self.box)
        return self.vector


class Foreground:
    """Reuse the same three work images for the lifetime of one tracker."""
    def __init__(self, background):
        self.road = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
        self.buffers = tuple(np.empty_like(self.road) for _ in range(3))
        self.gain = self.buffers[1]
        self.kernel = np.ones((3, 3), np.uint8)
        self._scratch = local()

    def images(self, image, out=None):
        """Gray, gain and mask of one frame. Without out, new images are made."""
        gray, gain, mask = out or (None, None, None)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY, dst=gray)
        gain = cv2.subtract(gray, self.road, dst=gain)
        # A white car also darkens some squares on a checkered grid. Include
        # both signs for shape, but use only brighter pixels for body paint.
        mask = cv2.absdiff(gray, self.road, dst=mask)
        cv2.threshold(mask, 32, 255, cv2.THRESH_BINARY, dst=mask)
        # Opening followed by closing shares two consecutive dilations.
        cv2.erode(mask, self.kernel, dst=mask)
        cv2.dilate(mask, self.kernel, iterations=2, dst=mask)
        cv2.erode(mask, self.kernel, dst=mask)
        return gray, gain, mask

    def prepare(self, image, images=None):
        """Prepare one frame while the tracker consumes the previous frame.

        Only gain and regions outlive this call. Each worker can therefore
        reuse its own gray image and mask without touching queued results.
        """
        if images is None:
            if not hasattr(self._scratch, 'buffers'):
                self._scratch.buffers = (np.empty_like(self.road), None, np.empty_like(self.road))
            images = self.images(image, self._scratch.buffers)
        gray, gain, mask = images
        return gain, _regions(image, self.road, gray, gain, mask)

    def extract(self, image, prepared=None):
        """Regions of one frame, from prepare() for this image if given."""
        if prepared is None:
            prepared = self.prepare(image, self.images(image, self.buffers))
        self.gain, regions = prepared
        return regions


def _regions(image, road, gray, gain, mask):
    regions = []
    # The pixel limits were set on 1920 px recordings. In a smaller copy of
    # the same scene a distant car covers fewer pixels, so scale them.
    scale = min(1., gray.shape[1] / 1920.)
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = box = cv2.boundingRect(contour)
        if (w < 4*scale or h < 3*scale or w*h < 40*scale**2 or max(w, h) > .14*gray.shape[1]
                or w > 7*h or h > 3*w):
            continue
        roi = np.s_[y:y+h, x:x+w]
        # Masked means in OpenCV avoid copies of the body pixels.
        body = cv2.bitwise_and(cv2.compare(gain[roi], 20, cv2.CMP_GT),
                               cv2.compare(gray[roi], 78, cv2.CMP_GT))
        area = cv2.countNonZero(body)
        if area < max(10*scale**2, .1*w*h) or cv2.mean(road[roi], body)[0] > 143:
            continue
        b, g, r, _ = cv2.mean(image[roi], body)
        contrast = cv2.mean(gain[roi], body)[0]
        k = 100 / max(55., contrast)
        regions.append(Region((x+w/2, y+h/2), box, area, contrast, ((b-g)*k, (r-g)*k)))
    return regions
