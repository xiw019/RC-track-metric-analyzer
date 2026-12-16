"""Take away the motion cue and see who still knows which car is which.

Blackout: every 10 s all cars vanish (the frame is replaced by the background)
for a while, from 15 s on. Rate: only every k-th frame is processed.
Reference: the undisturbed run, whose identities were checked by eye in near
views. Scored only on frames that are not blacked out.

    python -m lab.stress runs/ref/tracks.json ...
"""
import json, sys, threading
from dataclasses import replace
from pathlib import Path
import numpy as np
from src.core.frame_reader import tracking_frames
from src.core.traffic import TrafficTracker
from .compare import score
from .guard import Guarded
from .hybrid import _make
from .session import open_session


def make(kind, s):
    if kind == "studio": return TrafficTracker.try_create(s.first, s.boxes, s.background, s.fps, None, False, s.frames)
    if kind == "studio+learn": return TrafficTracker.try_create(s.first, s.boxes, s.background, s.fps, None, True, s.frames)
    t = _make(s, True, False)
    return Guarded(s, t, 1.) if t and kind == "mask+guard" else t


def run(s, kind, dark=0., skip=1):
    tr = make(kind, replace(s, fps=s.fps / skip, end=s.start + (s.end - s.start) // skip))  # fps and frame count as seen
    if tr is None: return None, set()
    cars, hidden, t = [[] for _ in s.boxes], set(), 0
    with tracking_frames(s.video, s.start + 1, s.end, threading.Event(), prefetch=False) as frames:
        for index, image, *_ in frames:
            if (index - s.start) % skip: continue
            t += 1; sec = t * skip / s.fps
            if dark and sec > 15 and (sec - 15) % 10 < dark: image = s.background; hidden.add(index)
            for c, row in zip(cars, tr.update(image, t)):
                c.append(dict(frame=index, x=float(row.point[0]), y=float(row.point[1]), bbox=[float(v) for v in row.bbox], observed=bool(row.observed)))
    return dict(engine=kind, timing=dict(median_ms=0), cars=[dict(id=i, samples=c) for i, c in enumerate(cars)]), hidden


if __name__ == "__main__":
    kinds = ["studio", "studio+learn", "mask", "mask+guard"]; total = {}
    for path in sys.argv[1:]:
        ref = json.loads(Path(path).read_text()); s = open_session(ref["video"], ref["start"], ref["end"] - ref["start"] + 1, ref["boxes"])
        for name, kw in [("dark 0.25s", dict(dark=.25)), ("dark 0.5s", dict(dark=.5)), ("dark 1s", dict(dark=1.)), ("dark 2s", dict(dark=2.)),
                         ("30 fps", dict(skip=2)), ("20 fps", dict(skip=3)), ("15 fps", dict(skip=4))]:
            for k in kinds:
                r, hidden = run(s, k, **kw)
                if r is None: print(path, name, k, "refused"); continue
                for c in r["cars"]: c["samples"] = [q for q in c["samples"] if q["frame"] not in hidden and q["frame"] >= s.start + 15 * s.fps]
                x = score(ref, r); total.setdefault((name, k), []).append([x[q] for q in ("correct", "swapped", "wrong", "missed")])
        print("done", path, flush=True)
    print(f"{'after 15 s':14s}{'engine':14s}{'correct':>9s}{'swapped':>9s}{'wrong':>9s}{'missed':>9s}   clips")
    for (name, k), v in total.items(): print(f"{name:14s}{k:14s}" + "".join(f"{q:9.3f}" for q in np.mean(v, 0)) + f"   {len(v)}  worst {min(q[0] for q in v):.3f}")
