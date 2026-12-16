"""Apply IdentityGuard live (engine traffic-mask-guard) or to saved tracks.

    python -m lab.guard runs/x/tracks.json --background runs/bg.npy --out runs/x_guard
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.core.frame_reader import read_frames
from src.core.reid import describe

from .engines import register
from .hybrid import _make
from .identity_guard import TICK_S, IdentityGuard

VIEW_EVERY_S = .1


def view(image, background, box):
    H, W = image.shape[:2]
    x, y, w, h = (int(round(v)) for v in box)
    x, y = min(max(x, 0), W - 2), min(max(y, 0), H - 2)
    roi = np.s_[y:y + max(h, 2), x:x + max(w, 2)]
    crop = image[roi]
    fg = np.abs(crop.astype(np.int16) - background[roi].astype(np.int16)).sum(2) > 45
    v = np.asarray(describe(crop, fg), np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-8)


def visible(rows):
    """Indices of observed cars that no other observed car overlaps. rows: (x, y, box, observed)."""
    for i, (x, y, box, seen) in enumerate(rows):
        if seen and not any(j != i and o[3] and math.dist((x, y), o[:2]) < 1.5 * max(box[2:]) for j, o in enumerate(rows)):
            yield i


class Guarded:
    def __init__(self, session, tracker, margin):
        self.tracker, self.background, self.fps = tracker, session.background, session.fps
        self.foreground = tracker.foreground
        self.guard = IdentityGuard(len(session.boxes), margin)
        self.initial_samples = tracker.initial_samples
        self.every, self.period = max(1, round(VIEW_EVERY_S * self.fps)), max(1, round(TICK_S * self.fps))
        self.views = {}

    def update(self, image, t, **kw):
        out = self.tracker.update(image, t, **kw)
        if t % self.every == 0:
            rows = [(*r.point, r.bbox, r.observed) for r in out]
            for i in visible(rows):
                self.views.setdefault(i, []).append(view(image, self.background, rows[i][2]))
        if t % self.period == 0:
            self.guard.tick(t / self.fps, {k: np.stack(v) for k, v in self.views.items()})
            self.views = {}
        result = [None] * len(out)
        for track, car in enumerate(self.guard.owner):
            result[car] = out[track]
        return result


def _live(session, margin=1.):
    tracker = _make(session, True, False)
    return Guarded(session, tracker, margin) if tracker else None


register("traffic-mask-guard")(_live)


def guard_tracks(r, background, margin=1.):
    """Causal pass over saved tracks. Returns the relabelled result and the guard."""
    cars, fps = r["cars"], r["fps"]
    n, every, period = len(cars), round(VIEW_EVERY_S * fps), round(TICK_S * fps)
    g, out, views = IdentityGuard(n, margin), [[] for _ in cars], {}
    length = len(cars[0]["samples"])
    marks = list(range(every, length, every))
    owner, done = g.owner.copy(), 0
    for i in range(0, len(marks), 24):
        block = marks[i:i + 24]
        for k, image in zip(block, read_frames(Path(r["video"]), [cars[0]["samples"][k]["frame"] for k in block])):
            rows = [(s["x"], s["y"], s["bbox"], s["observed"]) for s in (c["samples"][k] for c in cars)]
            for c in visible(rows):
                views.setdefault(c, []).append(view(image, background, rows[c][2]))
            if k % period == 0:
                for q in range(done, k):
                    for c in range(n): out[owner[c]].append(cars[c]["samples"][q])
                done = k
                owner = g.tick(k / fps, {c: np.stack(v) for c, v in views.items()}).copy()
                views = {}
    for q in range(done, length):
        for c in range(n): out[owner[c]].append(cars[c]["samples"][q])
    return {**r, "engine": r["engine"] + "+guard", "cars": [dict(id=i, samples=s) for i, s in enumerate(out)]}, g


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tracks", type=Path)
    p.add_argument("--background", type=Path, required=True)
    p.add_argument("--margin", type=float, default=1.)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result, g = guard_tracks(json.loads(a.tracks.read_text()), np.load(a.background), a.margin)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "tracks.json").write_text(json.dumps(result))
    print(f"{result['engine']}: {len(g.events)} corrections at {[round(t, 1) for t, _ in g.events][:20]} s, "
          f"{g.rejected} passes not learned")


if __name__ == "__main__":
    main()
