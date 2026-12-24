"""Foreground measurements from a fixed camera. No timing or identity decisions."""

import cv2
import numpy as np

from ..domain.practice import MAX_CARS, Observation, detection_order


def body_light(patch):
    """Retain overall and central brightness, including dark windows between stripes."""
    h, w = patch.shape[:2]
    center = patch[h//4:h-h//4, w//4:w-w//4]
    return tuple(sum(cv2.mean(region)[:3]) / 765 for region in (patch, center))


class Discovery:
    def __init__(self, area):
        self.mask = np.zeros((720, 1280), np.uint8)
        if area:
            cv2.fillPoly(self.mask, [np.int32(area)], 255)
        else:
            self.mask.fill(255)
        self.kernel = np.ones((3, 3), np.uint8)
        self.reference = None
        self.seed = []

    def detect(self, picture):
        if self.reference is None:
            self.seed.append(picture.copy())
            if len(self.seed) == 9:
                self.reference = np.partition(np.asarray(self.seed), 4, axis=0)[4].astype(np.float32)
                self.seed.clear()
            return []
        background = cv2.convertScaleAbs(self.reference)
        # Local extrema suppress vibrating rail edges. A strong change in any
        # channel can reveal coloured bodywork on a dark racing surface.
        bright = cv2.subtract(picture, cv2.dilate(background, self.kernel))
        dark = cv2.subtract(cv2.erode(background, self.kernel), picture)
        stable = cv2.inRange(cv2.max(bright, dark), (0, 0, 0), (38, 38, 38))
        cv2.accumulateWeighted(picture, self.reference, .035, mask=stable)
        motion = cv2.bitwise_and(cv2.bitwise_not(stable), self.mask)
        motion = cv2.morphologyEx(motion, cv2.MORPH_CLOSE, self.kernel)
        contours, _ = cv2.findContours(motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions = [(cv2.boundingRect(c), area) for c in contours if (area := cv2.contourArea(c)) >= 6]
        regions.sort(key=lambda region: detection_order(*region))
        found = []
        for box, area in regions:
            x, y, w, h = box
            if min(w, h) < 3 or max(w, h) > 125 or area < .15 * w * h:
                continue
            if max(w, h) > 4 * min(w, h) or not self.mask[y + h // 2, x + w // 2]:
                continue
            patch = picture[y:y+h, x:x+w]
            body = cv2.inRange(bright[y:y+h, x:x+w], (0, 0, 0), (34, 34, 34)) == 0
            pixels = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[body]
            if len(pixels) < max(5, .07 * w * h):
                continue
            hue, saturation, value = pixels.T
            bins = np.where(value < 55, 8, np.where(saturation < 65,
                            np.where(value > 165, 9, 10), ((hue.astype(int) + 11) * 8 // 180) % 8))
            palette = tuple((np.bincount(bins, minlength=11) / len(bins)).tolist())
            # Preserve faint body colour when the saturation bins report white.
            b, g, r, _ = cv2.mean(patch, mask=body.astype(np.uint8))
            peak = max(1., b, g, r)
            chroma = ((r - g) / peak, (b - g) / peak)
            found.append(Observation(box, palette, chroma, body_light(patch), area))
            if len(found) == MAX_CARS:
                break
        return found
