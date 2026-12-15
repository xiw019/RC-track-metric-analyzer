"""Recover visually supported gaps in an offline recording.

Position forecasts seed sparse optical flow. They never become measurements.
Track from the two original observations independently, then require the two
centres to agree. Unknown samples are left for lap timing to handle separately.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from threading import Event
from typing import Callable

import cv2
import numpy as np
from .video_time import frame_count, seek


def _point(row):
    return np.array([row["x"], row["y"]], dtype=np.float64)


def _anchor(row):
    if not row.get("observed") or row.get("state") in (
            "lost", "predicted", "candidate", "bidirectional"):
        return False
    box = row.get("bbox")
    return (box is not None and len(box) == 4 and min(box[2:]) >= 5
            and np.isfinite(box).all() and np.isfinite(_point(row)).all()
            and all(p <= c <= p+s for p, c, s in zip(box, _point(row), box[2:])))


def _intervals(rows, fps):
    """Yield bounded gaps. A user correction separates tracking runs."""
    start = None
    for i, row in enumerate(rows):
        if not row["observed"]:
            if start is None:
                start = i
            continue
        if start is not None and start > 0 and i-start <= min(45, round(fps*.8)):
            span = rows[start-1:i+1]
            if (_anchor(span[0]) and _anchor(span[-1])
                    and all(r["state"] not in ("corrected", "initialized")
                            and r["frame"] == span[0]["frame"]+j
                            for j, r in enumerate(span[1:], 1))):
                yield span
        start = None


def _crop(span, width, height, allowed):
    """Bound both camera-space reach and memory before decoding a gap."""
    ends = span[0], span[-1]
    points = np.stack([_point(row) for row in ends])
    sizes = np.array([row["bbox"][2:] for row in ends])
    if ((points < 0).any() or (points >= (width, height)).any()
            or (sizes > (width, height)).any() or (sizes.max(0) > 2.5*sizes.min(0)).any()
            or math.dist(*points) > 3*max(sizes.mean(0))*(len(span)-1)):
        return None
    if allowed is not None and not all(allowed(tuple(_point(r)), r["frame"]) for r in ends):
        return None
    margin = math.ceil(2*sizes.max())
    lo = np.maximum(0, points.min(0).astype(int)-margin)
    hi = np.minimum((width, height), points.max(0).astype(int)+margin+1)
    # Up to six cars may have overlapping intervals on a 4K recording.
    if np.prod(hi-lo)*len(span) > 16*1024**2:
        return None
    return lo, hi


def _flow(previous, current, center, guess, size, isolated):
    """Estimate translation using foreground corners and a round-trip check."""
    height, width = previous.shape
    lo = np.maximum(0, np.floor(center-size/2).astype(int))
    hi = np.minimum((width, height), np.ceil(center+size/2).astype(int)+1)
    roi = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
    if min(hi-lo) < 5:
        return None
    # Keep static barriers and floor seams out of the consensus.
    changed = cv2.absdiff(previous[roi], current[roi])
    mask = cv2.dilate(cv2.threshold(changed, 12, 255, cv2.THRESH_BINARY)[1], None)
    points = cv2.goodFeaturesToTrack(previous[roi], 24, .02, 2, mask=mask)
    if points is None or len(points) < 2:
        return None
    points = points.reshape(-1, 2) + lo.astype(np.float32)
    # Seed at native resolution: at a coarser level a distant 10 px car
    # vanishes into the rail. A motion-only pass can use a wider patch.
    window = 17 if isolated else int(np.clip(min(size)*.5, 11, 17)) | 1
    settings = dict(winSize=(window, window), maxLevel=0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    predicted = points + (guess-center).astype(np.float32)
    following, ok, err = cv2.calcOpticalFlowPyrLK(
        previous, current, points, predicted, **settings)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(
        current, previous, following, points.copy(), **settings)
    visible = ((ok.ravel() != 0) & (rev.ravel() != 0) & (err.ravel() < 35)
               & (np.linalg.norm(points-back, axis=1) < 1.5)
               & ((following >= 0) & (following < (width, height))).all(axis=1))
    offsets = (following-points)[visible]
    if len(offsets) < 2:
        return None
    median = np.median(offsets, axis=0)
    consistent = np.linalg.norm(offsets-median, axis=1) < max(1.8, max(size)*.11)
    if consistent.sum() < max(2, .55*len(offsets)):
        return None
    motion = np.median(offsets[consistent], axis=0)
    estimate = center+motion
    if (math.dist(estimate, guess) > max(size)*.65
            or not (0 <= estimate[0] < width and 0 <= estimate[1] < height)):
        return None
    return estimate


def _walk(images, guide, sizes, direction, cancel, isolated):
    """Propagate in one direction, restarting only from a real anchor."""
    start = 0 if direction == 1 else len(images)-1
    stop = len(images)-1-start
    positions = {start: guide[start]}
    for i in range(start+direction, stop, direction):
        if cancel.is_set():
            break
        prev = i-direction
        point = None
        if prev in positions:
            point = _flow(images[prev], images[i], positions[prev], guide[i], sizes[prev], isolated)
        if point is None and prev != start:
            # Try matching directly across an occlusion without propagating
            # an unsupported position through the occluded frames.
            point = _flow(images[start], images[i], guide[start], guide[i], sizes[start], isolated)
        if point is not None:
            positions[i] = point
    return positions


def _bridge(span, images, origin, cancel):
    left, right = span[0], span[-1]
    n = len(span)-1
    sizes = np.linspace(left["bbox"][2:], right["bbox"][2:], n+1)
    scale = max(sizes.mean(axis=0))
    guide = np.linspace(_point(left)-origin, _point(right)-origin, n+1)
    # RF-DETR can guide the local search on corners. It cannot confirm itself.
    for i, row in enumerate(span[1:-1], 1):
        hit = row.get("recovery")
        if hit and hit.get("score", 0) >= .5:
            proposed = _point(hit)-origin
            if math.dist(proposed, guide[i]) < scale:
                guide[i] = proposed
    confirmed = {}
    for isolated in (False, True):
        if cancel.is_set():
            return
        if len(confirmed) == n-1:
            break
        view = images
        if isolated:
            # Suppress fixed rails when their stronger edges defeat flow.
            subset = np.linspace(0, n, min(5, n+1), dtype=int)
            background = np.median([images[i] for i in subset], axis=0).astype(np.uint8)
            view = [cv2.absdiff(im, background) for im in images]
        forward = _walk(view, guide, sizes, 1, cancel, isolated)
        backward = _walk(view, guide, sizes, -1, cancel, isolated)
        for i, row in enumerate(span[1:-1], 1):
            if i in confirmed or i not in forward or i not in backward:
                continue
            discrepancy = math.dist(forward[i], backward[i])
            if discrepancy > min(10., max(2., .26*max(sizes[i]))):
                continue
            # Both terms are optical measurements. Weight each track by
            # proximity to its observed anchor to reduce cumulative drift.
            local = ((n-i)*forward[i]+i*backward[i])/n
            point = origin+local
            hit = row.get("recovery")
            if hit and hit.get("score", 0) >= .85 and math.dist(
                    point, _point(hit)) > .45*max(sizes[i]):
                continue
            if isolated:
                # A disappearance from a busy background can itself look
                # like a new feature in a difference image. Check real pixels.
                patch = cv2.getRectSubPix(images[i], tuple(sizes[i].astype(int)), tuple(local))
                if patch.std() < 5:
                    continue
            confirmed[i] = (point, discrepancy)
    # A local jump straight back is ambiguous even when both passes find
    # the same high-contrast shape (e.g. a second car crossing the track).
    path = {0: _point(left), n: _point(right)}
    path.update((i, point) for i, (point, _) in confirmed.items())
    for i, (point, discrepancy) in confirmed.items():
        if i-1 in path and i+1 in path:
            midpoint = (path[i-1]+path[i+1])*.5
            if math.dist(point, midpoint) > .5*max(sizes[i]):
                continue
        yield span[i], point, sizes[i], discrepancy


def _overlap(p, size, q, other_size):
    return (np.abs(p-q) < .32*(size+other_size)).all()


def refine(video_path: Path, result: dict, cancel: Event,
           progress: Callable[[float, str], None], *, allowed=None) -> dict:
    """Attach only confirmed measurements. Cancellation leaves the input alone."""
    if cancel.is_set():
        return result
    fps = result["video"]["fps"]
    cars = result["cars"]
    missing = sum(not row["observed"] for car in cars for row in car["samples"])
    spans = [s for car in cars for s in _intervals(car["samples"], fps)]
    attempted = 0
    candidates = defaultdict(list)
    if spans:
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise ValueError("Cannot open video for bidirectional tracking.")
            width = round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            for key, value in (("width", width), ("height", height),
                               ("frames", frame_count(cap, video_path))):
                expected = result["video"].get(key)
                if value and expected and value != expected:
                    raise ValueError(f"Recording and tracking {key} do not match.")
            starts = defaultdict(list)
            ends = defaultdict(list)
            for k, span in enumerate(spans):
                bounds = _crop(span, width, height, allowed)
                if bounds is not None:
                    starts[span[0]["frame"]].append((k, *bounds))
                    ends[span[-1]["frame"]].append(k)
                    attempted += len(span)-2
            active = {}
            progress(0, "Checking gaps in both directions")
            # Decode once for all cars. Store only cropped patches for the
            # currently open intervals instead of retaining full video frames.
            first, last = min(starts, default=0), max(ends, default=-1)
            if first and not seek(cap, video_path, first):
                raise ValueError("Cannot seek to the first gap for bidirectional tracking.")
            for frame in range(first, last+1):
                if cancel.is_set():
                    return result
                if not cap.grab():
                    raise ValueError(f"Cannot decode frame {frame} for bidirectional tracking.")
                for k, lo, hi in starts.get(frame, ()):
                    active[k] = (lo, hi, [])
                if not active:
                    continue
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot read frame {frame} for bidirectional tracking.")
                for lo, hi, images in active.values():
                    region = image[lo[1]:hi[1], lo[0]:hi[0]]
                    images.append(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY))
                for k in ends.get(frame, ()):
                    lo, _, images = active.pop(k)
                    for candidate in _bridge(spans[k], images, lo, cancel):
                        row, point, _, _ = candidate
                        if allowed is None or allowed(tuple(point), row["frame"]):
                            candidates[row["frame"]].append(candidate)
                    progress((frame-first)/(last-first), "Checking gaps in both directions")
        finally:
            cap.release()

    if cancel.is_set():
        return result
    occupied = defaultdict(list)
    for car in cars:
        for row in car["samples"]:
            if row["frame"] in candidates and row["observed"] and row.get("bbox"):
                occupied[row["frame"]].append((_point(row), np.asarray(row["bbox"][2:])))
    accepted = 0
    for frame, hits in candidates.items():
        for row, point, size, error in hits:
            if any(_overlap(point, size, q, s) for q, s in occupied[frame]):
                continue
            if any(row is not other and _overlap(point, size, q, s)
                   for other, q, s, _ in hits):
                continue
            box = np.minimum(np.maximum(0, point-size/2), (width, height)-size)
            row.update(original_state=row["state"], state="bidirectional", observed=True,
                       x=float(point[0]), y=float(point[1]), bbox=[*box.tolist(), *size.tolist()],
                       flow_disagreement_px=round(error, 3))
            accepted += 1
    result["bidirectional"] = dict(gaps=len(spans), attempted=attempted, accepted=accepted,
                                   skipped=missing-attempted)
    progress(1, f"Bidirectional tracking · {accepted} / {attempted} positions confirmed")
    return result
