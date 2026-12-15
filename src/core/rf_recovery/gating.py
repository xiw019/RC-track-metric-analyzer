"""Select candidate boxes in original image coordinates; all indices are zero-based."""
import math
import cv2
import numpy as np

SIDE = 192
# Discovery sees more distractors than recovery, which has a known track.
MIN_DISCOVERY_SCORE = .90


def forecast(history, frame_index):
    """Use only past observations. Candidates never change our motion history."""
    points = np.asarray(history[-5:], dtype=np.float64)
    last = points[-1]
    dt = frame_index - last[0]
    speed = np.zeros(2)
    if len(points) > 1:
        speed = np.median(np.diff(points[:, 1:], axis=0) /
                          np.diff(points[:, :1], axis=0), axis=0)
    return *(last[1:] + speed * dt), int(dt)


def window(image, center, side=SIDE):
    h, w = image.shape[:2]
    if min(h, w) < side:
        raise ValueError(f"Image smaller than the {side} px crop")
    x = min(max(round(center[0] - side / 2), 0), w - side)
    y = min(max(round(center[1] - side / 2), 0), h - side)
    return image[y:y + side, x:x + side], (x, y, side, side)


def change(gray, backgrounds, box):
    """Reject an object already present at the same spot, allowing slight camera drift."""
    cx, cy, w, h = box
    x0, y0 = max(0, round(cx-w/2)), max(0, round(cy-h/2))
    x1, y1 = min(gray.shape[1], round(cx+w/2)), min(gray.shape[0], round(cy+h/2))
    patch = gray[y0:y1, x0:x1]
    if not patch.size:
        return 0.
    errors = []
    for bg in backgrounds:
        region = bg[max(0, y0-16):y1+16, max(0, x0-16):x1+16]
        minimum = cv2.minMaxLoc(cv2.matchTemplate(region, patch, cv2.TM_SQDIFF))[0]
        errors.append(math.sqrt(max(minimum, 0.) / patch.size))
    return float(np.median(errors))


def _ranked(boxes, scores, prior, gray, backgrounds, threshold):
    cx, cy, steps = prior
    if not (1 <= steps <= 10):
        return None
    gate = min(SIDE / 2, 24 + 10 * (steps-1))
    dist = np.linalg.norm(boxes[:, :2] - (cx, cy), axis=1)
    dims = boxes[:, 2:]
    eligible = np.flatnonzero((scores >= threshold) & (dist <= gate)
                              & (dims.min(axis=1) >= 4) & (dims.max(axis=1) <= SIDE * .6))
    rank = scores - .25 * (dist / gate)**2
    for idx in eligible[np.argsort(-rank[eligible])]:
        if change(gray, backgrounds, boxes[idx]) >= 30:
            yield int(idx)


def select(boxes, scores, prior, gray, backgrounds, threshold=.5):
    """Return the best candidate for one missing car, or None."""
    return next(_ranked(boxes, scores, prior, gray, backgrounds, threshold), None)


def predictions(boxes, scores, prior, gray, backgrounds, multiple, threshold=MIN_DISCOVERY_SCORE):
    """Discovery can see several cars in one crop. Recovery has a single prior."""
    def hit(idx):
        cx, cy, w, h = map(float, boxes[idx])
        return dict(x=cx, y=cy, bbox=[cx-w/2, cy-h/2, w, h], score=float(scores[idx]))
    if multiple:
        return [hit(i) for i in _ranked(boxes, scores, prior, gray, backgrounds, threshold)]
    idx = select(boxes, scores, prior, gray, backgrounds)
    return None if idx is None else hit(idx)
