"""Propose cars for manual confirmation in a paused video frame."""
import math

import cv2
import numpy as np

from .gating import MIN_DISCOVERY_SCORE, SIDE

LONG_EDGE = 1280
MAX_CROPS = 72
# Discovery offers a shortlist. Only the cars selected by the user are tracked.
MAX_SUGGESTIONS = 12
# Without track limits a light, a shop window or a hand can also look like a car.
# On eight clips .95 dropped 21 of 28 false suggestions and 4 of 152 cars.
MIN_UNLIMITED_SCORE = .95


def reference_frames(frame, start, last, fps):
    """Sample within the selected interval, including time for a standing start."""
    # The motion vote needs a majority of views without the parked car.
    # Use at most five references, the same budget as search().
    radius = max(1, round(5*fps))
    lo, hi = max(start, frame-radius), min(last, frame+radius)
    if hi-lo >= 2*fps:
        indices = set(map(int, np.linspace(lo, hi, 5)))
    else:
        indices = {min(max(frame+round(t*fps), start), last) for t in (.4, -.4, 1, -1)}
    indices.discard(frame)
    if len(indices) < 2:
        indices.update({start, (start+last)//2, last} - {frame})
    return sorted(indices)


def _motion(gray, backgrounds):
    # Neighboring pixels account for a small camera shake at the track rails.
    votes = np.zeros_like(gray)
    kernel = np.ones((9, 9), np.uint8)
    for bg in backgrounds:
        brighter = cv2.subtract(gray, cv2.dilate(bg, kernel))
        darker = cv2.subtract(cv2.erode(bg, kernel), gray)
        votes += cv2.max(brighter, darker) > 28
    return (votes > len(backgrounds) // 2).astype(np.uint8)


def _centers(mask):
    h, w = mask.shape
    # Cover foreground components as well as an overlapping grid.
    count, _, stats, xy = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    objects = [i for i in range(1, count)
               if 12 <= stats[i, 4] <= SIDE**2 // 4 and max(stats[i, 2:4]) <= SIDE * .6]
    objects.sort(key=lambda i: -int(stats[i, 4]))
    points = [tuple(map(float, xy[i])) for i in objects[:12]]

    # The detector's 96 px circular search gate fully covers each 128 px cell.
    def axis(length):
        n = math.ceil(length / 128)
        return [(i + .5) * length / n for i in range(n)]

    grid = []
    r = SIDE // 2
    for y in axis(h):
        for x in axis(w):
            roi = mask[max(0, int(y)-r):int(y)+r, max(0, int(x)-r):int(x)+r]
            area = cv2.countNonZero(roi)
            if area >= 12:
                grid.append((area, (x, y)))
    points.extend(p for _, p in sorted(grid, reverse=True))
    unique = []
    for point in points:
        if all(math.dist(point, other) >= 8 for other in unique):
            unique.append(point)
            if len(unique) == MAX_CROPS:
                break
    return unique


def _duplicate(a, b):
    x, y, w, h = a["bbox"]
    u, v, s, t = b["bbox"]
    overlap = max(0., min(x+w, u+s)-max(x, u)) * max(0., min(y+h, v+t)-max(y, v))
    return (overlap >= .45 * min(w*h, s*t) or
            math.hypot(a["x"]-b["x"], a["y"]-b["y"]) < .35 * max(w, h, s, t))


def search(frame_bgr, backgrounds_gray: list, detector, *, allowed=None) -> list[dict]:
    """Return ranked suggestions in original coordinates, possibly none."""
    if not backgrounds_gray:
        return []
    h, w = frame_bgr.shape[:2]
    if min(h, w) < 8:
        return []
    scale = min(1., LONG_EDGE / max(h, w))
    width, height = max(1, round(w*scale)), max(1, round(h*scale))
    if min(width, height) < 8:
        return []

    def reduce(image):
        if image.shape[:2] != (h, w):
            raise ValueError("Reference frames must match the selected frame.")
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA) if scale < 1 else image

    frame = reduce(frame_bgr)
    backgrounds = [reduce(bg) for bg in backgrounds_gray[:5]]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    candidates = []
    lowest = MIN_DISCOVERY_SCORE if allowed is not None else MIN_UNLIMITED_SCORE

    def proposals():
        for x, y in _centers(_motion(gray, backgrounds)):
            found = detector(frame, (x, y, 9), gray, backgrounds)
            if isinstance(found, list):
                yield from found
            elif found:
                yield found

    for hit in proposals():
        if hit is None or not lowest <= hit["score"] <= 1:
            continue
        cx, cy = float(hit["x"]), float(hit["y"])
        bw, bh = map(float, hit["bbox"][2:])
        if not (0 <= cx < width and 0 <= cy < height and 4 <= bw <= SIDE*.6 and 4 <= bh <= SIDE*.6):
            continue
        # Allow a small margin for motion blur when initializing the tracker.
        rx, ry = bw / 2 + max(2., bw*.10), bh / 2 + max(2., bh*.10)
        x0, y0 = max(0., cx-rx) * w / width, max(0., cy-ry) * h / height
        x1, y1 = min(width, cx+rx) * w / width, min(height, cy+ry) * h / height
        if min(x1-x0, y1-y0) < 5:
            continue
        candidates.append(dict(x=cx*w/width, y=cy*h/height, score=float(hit["score"]),
                               bbox=[x0, y0, x1-x0, y1-y0]))
    result = []
    for candidate in sorted(candidates, key=lambda hit: -hit["score"]):
        # Apply track limits before spending a slot on a suggestion.
        if allowed is not None and not allowed((candidate["x"], candidate["y"])):
            continue
        if not any(_duplicate(candidate, previous) for previous in result):
            result.append(candidate)
            if len(result) == MAX_SUGGESTIONS:
                break
    return result
