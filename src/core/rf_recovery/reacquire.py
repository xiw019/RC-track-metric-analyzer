"""Find a car again during a long gap.

Short recovery searches only the ten frames after a measurement. When a car
is missed for longer, for example while it slows in a hairpin, nothing looked
for it until the tracker happened to catch it again. Search sampled frames of
such a gap near where the car could have driven. Accept a detection only if it
is moving, unclaimed by another car, reachable at the car's own top speed from
the last sighting and from the next measurement, and looks like the car.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .gating import SIDE
from .search import _motion

# Short recovery and confirmation cover up to ten frames after a sighting, so
# sightings eight frames apart leave gaps that they can fill and confirm.
STEP = 8
SHORT = 10
MAX_PROPOSALS = 24
# Bhattacharyya distance between colour histograms of the same car under
# motion blur stays well below this. Different liveries rarely do.
MAX_LOOK = .55
# Reach, size, look and motion already narrow the search, so accept a lower
# detector score than discovery in a whole frame.
MIN_SCORE = .8
# A car on a straight can be a motion-blurred smear the detector does not
# score. Then a moving blob may stand in, if it alone looks like the car.
BLOB_LOOK = .4
BLOB_MARGIN = .15
BLOB_SCORE = .5
# A moving blob may continue a track only after the detector has seen a car
# there. A tracker that has drifted onto a spectator must not be extended.
MIN_ANCHOR_SCORE = .5


def lost_runs(car, start_at=0):
    """Yield (last measurement, first measurement after, frames) for gaps longer than SHORT."""
    rows = car["samples"]
    left, run = None, []
    for row in rows:
        if row["frame"] < start_at:
            continue
        if row.get("state") in ("initialized", "corrected"):
            if left is not None and len(run) > SHORT:
                yield left, row, [r["frame"] for r in run]
            left, run = row, []
            continue
        if row["observed"]:
            if left is not None and len(run) > SHORT:
                yield left, row, [r["frame"] for r in run]
            left, run = row, []
        elif left is not None:
            run.append(row)
    if left is not None and len(run) > SHORT:
        yield left, None, [r["frame"] for r in run]


def motion_limits(car):
    """The car's size and a generous top speed, both in pixels and per frame."""
    rows = [r for r in car["samples"] if r["observed"] and r.get("bbox")]
    if len(rows) < 2:
        return None
    size = float(np.median([max(r["bbox"][2:]) for r in rows]))
    steps = [math.dist((a["x"], a["y"]), (b["x"], b["y"])) / (b["frame"] - a["frame"])
             for a, b in zip(rows, rows[1:]) if 0 < b["frame"] - a["frame"] <= 3]
    fast = float(np.percentile(steps, 95)) if len(steps) >= 5 else size / 2
    return size, max(1.5 * fast, .25 * size)


def appearance(frame, box, moving=None):
    """Colour and brightness of a box, normalised.

    With a motion mask, only the pixels that differ from the empty track
    count. A white or grey car is told apart by brightness, not by hue, and
    the floor inside the box would otherwise dominate.
    """
    x, y, w, h = box
    pad = .15 if moving is None else 0.
    x0, y0 = max(0, round(x + w * pad)), max(0, round(y + h * pad))
    x1, y1 = min(frame.shape[1], round(x + w * (1 - pad))), min(frame.shape[0], round(y + h * (1 - pad)))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    mask = None
    if moving is not None:
        mask = moving[y0:y1, x0:x1].copy()
        if cv2.countNonZero(mask) < 12:
            mask = None
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, [8, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def look(a, b):
    if a is None or b is None:
        return 1.
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def _overlaps(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    h = max(0, min(ay + ah, by + bh) - max(ay, by))
    return w * h > .3 * min(aw * ah, bw * bh)


class Search:
    """Follow one long gap of one car through its sampled frames, in order."""

    def __init__(self, car_index, left, right, frames, size, speed):
        self.car = car_index
        self.last = (left["frame"], left["x"], left["y"])
        self.left = left
        self.right = None if right is None else (right["frame"], right["x"], right["y"])
        self.size, self.speed = size, speed
        # Cars look much smaller at the far end of the track. Compare a
        # detection with the most recent box, not with the median size.
        self.box = max(left["bbox"][2:]) if left.get("bbox") else size
        self.look = None
        self.trusted = False
        end = frames[-1] if right is None else right["frame"] - 2
        self.frames = list(range(left["frame"] + STEP, end + 1, STEP))

    def reach(self, frame):
        """Centre and radius of the area the car could have reached."""
        f, x, y = self.last
        return x, y, self.speed * (frame - f) + self.size

    def plausible(self, frame, hit, stretch=2.):
        f, x, y = self.last
        if math.dist((hit["x"], hit["y"]), (x, y)) > self.speed * (frame - f) + self.size:
            return False
        if self.right is not None:
            g, u, v = self.right
            if math.dist((hit["x"], hit["y"]), (u, v)) > self.speed * (g - frame) + self.size:
                return False
        w, h = hit["bbox"][2:]
        return .5 * self.box <= max(w, h) <= stretch * self.box


def blobs(mask):
    """Moving regions of car size, as hits without a detector score."""
    # Join the pieces of a car that motion blur and white body panels split.
    count, _, stats, xy = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)))
    return [dict(x=float(xy[i][0]), y=float(xy[i][1]), bbox=[float(v) for v in stats[i, :4]],
                 score=BLOB_SCORE, source="motion")
            for i in range(1, count) if 12 <= stats[i, 4] <= SIDE ** 2 // 4]


def proposals(moving, areas, limit=MAX_PROPOSALS):
    """Centres of moving blobs inside the reachable areas, nearest first."""
    points = []
    for cx, cy, r in areas:
        near = sorted((d, (b["x"], b["y"])) for b in moving
                      if (d := math.dist((b["x"], b["y"]), (cx, cy))) <= r)
        points += [p for _, p in near[:limit]]
    unique = []
    for p in points:
        if all(math.dist(p, q) >= 24 for q in unique):
            unique.append(p)
    return unique[:limit * max(1, len(areas))]


def reacquire(cap, result, cancel, progress, predict, backgrounds, *, allowed=None, start_at=0):
    """Return [(row, hit)] sightings for long gaps. The result is not changed.

    cap is an open capture. backgrounds are grey frames spread over the run.
    """
    cars = result["cars"]
    searches = []
    for index, car in enumerate(cars):
        limits = motion_limits(car)
        if limits is None:
            continue
        for left, right, frames in lost_runs(car, start_at):
            search = Search(index, left, right, frames, *limits)
            if search.frames:
                searches.append(search)
    if not searches:
        return []
    by_frame = {}
    for search in searches:
        by_frame.setdefault(search.left["frame"], [])
        for f in search.frames:
            by_frame.setdefault(f, []).append(search)
    rows = [{r["frame"]: r for r in car["samples"]} for car in cars]
    found = []
    total = sum(len(s.frames) for s in searches)
    done = 0
    position = None
    for frame in sorted(by_frame):
        if cancel.is_set():
            return []
        if position is None or frame < position or frame - position > 300:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
                raise ValueError("Cannot seek for the long gap search.")
            position = frame
        while position < frame:
            if not cap.grab():
                raise ValueError(f"Cannot decode frame {position} for the long gap search.")
            position += 1
        ok, image = cap.read()
        position += 1
        if not ok:
            raise ValueError(f"Cannot decode frame {frame} for the long gap search.")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = _motion(gray, backgrounds)
        # The look of each car comes from its last measurement before the gap.
        for search in searches:
            box = search.left.get("bbox")
            if search.left["frame"] != frame or not box:
                continue
            seen = predict(image, (search.left["x"], search.left["y"], 1), gray, backgrounds,
                           multiple=True, threshold=MIN_ANCHOR_SCORE) or []
            search.trusted = any(_overlaps(hit["bbox"], box) for hit in seen)
            search.look = appearance(image, box, mask)
        active = [s for s in by_frame[frame] if s.look is not None]
        if not active:
            continue
        areas = [s.reach(frame) for s in active]
        moving = blobs(mask)
        claimed = [r[frame]["bbox"] for r in rows
                   if frame in r and r[frame]["observed"] and r[frame].get("bbox")]
        hits = []
        for point in proposals(moving, areas):
            for hit in predict(image, (*point, 9), gray, backgrounds, multiple=True, threshold=MIN_SCORE) or []:
                if hit["score"] < MIN_SCORE or any(_overlaps(hit["bbox"], box) for box in claimed):
                    continue
                if allowed is not None and not allowed((hit["x"], hit["y"]), frame):
                    continue
                if not any(math.dist((hit["x"], hit["y"]), (h["x"], h["y"])) < 8 for h in hits):
                    hits.append(dict(hit, source="detector"))
        spare = [b for b in moving
                 if not any(_overlaps(b["bbox"], box) for box in claimed + [h["bbox"] for h in hits])
                 and (allowed is None or allowed((b["x"], b["y"]), frame))]
        offset = len(hits)
        hits += spare
        # Each car takes the best looking reachable detection. One detection
        # that suits two cars is left for neither.
        choice = {}
        for search in active:
            done += 1
            options, fallback = [], []
            for n, hit in enumerate(hits):
                distance = look(search.look, appearance(image, hit["bbox"], mask))
                if n < offset:
                    if distance <= MAX_LOOK and search.plausible(frame, hit):
                        options.append((distance - .2 * hit["score"], n))
                elif search.trusted and distance <= MAX_LOOK and search.plausible(frame, hit, stretch=3.):
                    fallback.append((distance, n))
            if options:
                choice[search] = min(options)[1]
            elif fallback:
                fallback.sort()
                best = fallback[0]
                if best[0] <= BLOB_LOOK and (len(fallback) == 1 or fallback[1][0] - best[0] >= BLOB_MARGIN):
                    choice[search] = best[1]
        taken = [n for n in choice.values()]
        for search, n in choice.items():
            if taken.count(n) > 1:
                continue
            hit = dict(hits[n], search="long gap")
            if hit["source"] == "motion":
                # A blurred smear is longer than the car. Keep the centre and
                # the car's own size, so the tracker box stays car sized.
                side = search.box
                hit["bbox"] = [hit["x"] - side / 2, hit["y"] - side / 2, side, side]
            row = rows[search.car].get(frame)
            if row is None or row["observed"]:
                continue
            found.append((row, hit))
            search.last = (frame, hit["x"], hit["y"])
            search.box = max(hit["bbox"][2:])
            search.trusted = search.trusted or hit["source"] == "detector"
        progress(done / total, f"Looking for lost cars · {done} / {total}")
    return found
