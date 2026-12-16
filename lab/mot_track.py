"""Tracking by detection with general-purpose MOT association (Roboflow `trackers`).

Detections are Studio's own foreground bodies (traffic._Foreground), so this
compares association methods on identical input. General trackers create
anonymous IDs. A thin roster layer gives each selected car the tracker ID that
matches its selection, and after a loss links it to the nearest new, unclaimed
ID within the distance the car could have driven.

    python -m lab.mot_track VIDEO --start 6000 --frames 1200 --boxes runs/b.json --tracker ocsort --out runs/oc
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import threading
import time

import numpy as np
import supervision as sv
import trackers as T

from src.core.frame_reader import tracking_frames
from src.core.traffic import _Foreground

from .session import open_session
from .trackmask import predicate, track_mask

MAX_BODIES_S = 60.   # roster re-link reach: body lengths per second


def make_tracker(name: str, fps: float):
    common = dict(lost_track_buffer=int(fps), frame_rate=fps)
    if name == "bytetrack":
        return T.ByteTrackTracker(**common, track_activation_threshold=.3, high_conf_det_threshold=.5,
                                  minimum_consecutive_frames=1, minimum_iou_threshold=.05)
    if name == "ocsort":
        return T.OCSORTTracker(**common, minimum_consecutive_frames=1, minimum_iou_threshold=.05,
                               high_conf_det_threshold=.5)
    if name == "botsort":
        return T.BoTSORTTracker(**common, track_activation_threshold=.3, high_conf_det_threshold=.5,
                                minimum_consecutive_frames=1, enable_cmc=False)
    if name == "cbiou":
        # Buffered IoU enlarges boxes before matching, meant for fast, small objects.
        return T.CBIoUTracker(**common, track_activation_threshold=.3, high_conf_det_threshold=.5,
                              minimum_consecutive_frames=1)
    raise ValueError(name)


def detections(regions) -> sv.Detections:
    if not regions:
        return sv.Detections.empty()
    xyxy = np.array([[x, y, x + w, y + h] for x, y, w, h in (r.box for r in regions)], np.float32)
    conf = np.clip(np.array([r.contrast for r in regions], np.float32) / 100., .05, 1.)
    return sv.Detections(xyxy=xyxy, confidence=conf, class_id=np.zeros(len(regions), int))


def run(session, name: str, mask: bool = False) -> dict:
    fg = _Foreground(session.background)
    tracker = make_tracker(name, session.fps)
    allowed = predicate(track_mask(session.background)) if mask else lambda p: True
    n = len(session.boxes)
    owner: list[int | None] = [None] * n            # tracker id per car
    last = [(x + w / 2, y + h / 2, max(w, h), 0) for x, y, w, h in session.boxes]  # cx, cy, size, t
    cars = [[] for _ in range(n)]
    timing = []
    with tracking_frames(session.video, session.start, session.end, threading.Event(), prefetch=True) as frames:
        for index, image in frames:
            t = index - session.start
            t0 = time.perf_counter()
            out = tracker.update(detections([r for r in fg.extract(image) if allowed(r.point)]), frame=image)
            ids = [int(i) for i in out.tracker_id] if out.tracker_id is not None else []
            boxes = {i: out.xyxy[k] for k, i in enumerate(ids) if i >= 0}
            claimed = {o for o in owner if o is not None and o in boxes}
            # Each car keeps its id while the tracker reports it. Otherwise
            # take the nearest unclaimed id the car could have reached.
            for c in range(n):
                if owner[c] in boxes:
                    continue
                cx, cy, size, lt = last[c]
                reach = size * (1.5 + MAX_BODIES_S * (t - lt) / session.fps)
                best = min(((math.dist((cx, cy), _centre(b)), i) for i, b in boxes.items() if i not in claimed),
                           default=None)
                if best and best[0] <= reach:
                    owner[c] = best[1]
                    claimed.add(best[1])
            timing.append((time.perf_counter() - t0) * 1000)
            for c in range(n):
                if owner[c] in boxes:
                    x0, y0, x1, y1 = map(float, boxes[owner[c]])
                    last[c] = ((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0), t)
                    cars[c].append(dict(frame=index, x=last[c][0], y=last[c][1], bbox=[x0, y0, x1 - x0, y1 - y0],
                                        state="tracked", observed=True))
                else:
                    cx, cy, size, _ = last[c]
                    cars[c].append(dict(frame=index, x=cx, y=cy, bbox=[cx - size / 2, cy - size / 2, size, size],
                                        state="lost", observed=False))
    ms = np.array(timing[1:])
    return dict(video=str(session.video), start=session.start, end=session.end, fps=session.fps,
                engine=name + ("+mask" if mask else ""), requested=name, boxes=session.boxes,
                timing=dict(median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)), max_ms=float(ms.max())),
                cars=[dict(id=i, samples=s) for i, s in enumerate(cars)])


def _centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--frames", type=int, default=1200)
    p.add_argument("--boxes", type=Path, required=True)
    p.add_argument("--tracker", default="ocsort", choices=["bytetrack", "ocsort", "botsort", "cbiou"])
    p.add_argument("--mask", action="store_true", help="Ignore detections off the automatic track mask")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    session = open_session(a.video, a.start, a.frames, json.loads(a.boxes.read_text()))
    result = run(session, a.tracker, a.mask)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "tracks.json").write_text(json.dumps(result))
    t = result["timing"]
    print(f"{a.tracker}: {t['median_ms']:.1f} ms median, {t['p95_ms']:.1f} ms p95 -> {a.out / 'tracks.json'}")


if __name__ == "__main__":
    main()
