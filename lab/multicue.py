"""Multi-cue association for small vehicles, after the idea of arXiv 2611.00105.

That paper combines motion, IoU and appearance distances with weights set by ablation, adds
low-score rescue and protects the appearance memory. Only its abstract was readable, so the
formulas here are ours. Detections are Studio's foreground bodies on the track mask, appearance is
Studio's describe(). Weights are chosen on the first clip and reported on the second.

    python -m lab.multicue runs/tune/tracks.json runs/test/tracks.json
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import threading
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.core.frame_reader import tracking_frames
from src.core.traffic import _Foreground

from .compare import score
from .session import open_session
from .trackmask import predicate, track_mask

STRONG = 48     # contrast of a first-stage detection
REACH = 1.2     # gate, in body lengths, growing with the gap


def detect(ref, cache):
    """Per frame: list of (x, y, w, h, contrast, vector index). Cached."""
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return list(d["rows"]), d["vectors"]
    s = open_session(ref["video"], ref["start"], ref["end"] - ref["start"] + 1, ref["boxes"])
    fg, ok, rows, vectors = _Foreground(s.background), predicate(track_mask(s.background)), [], []
    with tracking_frames(s.video, s.start, s.end, threading.Event(), prefetch=True) as frames:
        for _, image in frames:
            row = []
            for r in fg.extract(image):
                if ok(r.point):
                    row.append((*r.box, r.contrast, len(vectors)))
                    v = np.asarray(r.embedding(image, fg.gain), np.float32)
                    vectors.append(v / max(np.linalg.norm(v), 1e-8))
            rows.append(np.array(row, float).reshape(-1, 6))
    packed = np.empty(len(rows), object)
    packed[:] = rows
    np.savez(cache, rows=packed, vectors=np.stack(vectors))
    return rows, np.stack(vectors)


def track(ref, rows, vectors, wm, wi, wa, rescue=True, protect=True, limit=1.):
    n, fps = len(ref["boxes"]), ref["fps"]
    B = np.array(ref["boxes"], float)
    pos, size, vel = B[:, :2] + B[:, 2:] / 2, B[:, 2:].copy(), np.zeros((n, 2))
    seen, memory, out = np.zeros(n, int), [None] * n, [[] for _ in range(n)]
    total = wm + wi + wa
    for t, D in enumerate(rows):
        gap = np.maximum(t - seen, 1)
        pred = pos + vel * np.minimum(gap, .25 * fps)[:, None]
        took, free = {}, list(range(len(D)))
        stages = [[j for j in free if D[j, 4] >= STRONG]] + ([[j for j in free if D[j, 4] < STRONG]] if rescue else [])
        for level, js in enumerate(stages):
            cars = [i for i in range(n) if i not in took and (level == 0 or gap[i] <= .3 * fps)]
            if not js or not cars:
                continue
            d = D[js]
            c, wh = d[:, :2] + d[:, 2:4] / 2, d[:, 2:4]
            C = np.full((len(cars), len(js)), 9.)
            for a, i in enumerate(cars):
                L = size[i].max()
                reach = L * REACH * min(1 + .4 * (gap[i] - 1), 25)
                dist = np.linalg.norm(c - pred[i], axis=1) / reach
                ratio = wh.max(1) / L
                # Boxes enlarged by half a body: plain IoU is zero for small, fast cars.
                lo = np.maximum(c - wh/2 - .5*L, pred[i] - size[i]/2 - .5*L)
                hi = np.minimum(c + wh/2 + .5*L, pred[i] + size[i]/2 + .5*L)
                inter = np.prod(np.maximum(hi - lo, 0), 1)
                iou = inter / (np.prod(wh + L, 1) + np.prod(size[i] + L) - inter)
                look = np.zeros(len(js)) if memory[i] is None else 1 - vectors[d[:, 5].astype(int)] @ memory[i]
                cost = (wm * dist + wi * (1 - iou) + wa * np.clip(look * 2, 0, 1)) / total
                C[a] = np.where((dist <= 1) & (ratio > .35) & (ratio < 2.5), cost, 9.)
            for a, b in zip(*linear_sum_assignment(np.minimum(C, limit + .01))):
                if C[a, b] <= limit:
                    took[cars[a]] = js[b]
        for i in range(n):
            if i in took:
                x, y, w, h, contrast, k = D[took[i]]
                c = np.array([x + w/2, y + h/2])
                if t:
                    step = (c - pos[i]) / gap[i]
                    vel[i] = step if gap[i] > 3 else .5 * vel[i] + .5 * step
                alone = all(np.linalg.norm(D[j, :2] + D[j, 2:4]/2 - c) > 1.5 * max(w, h) for j in range(len(D)) if j != took[i])
                # Protection: learn only strong, isolated, uninterrupted views of normal size.
                if not protect or memory[i] is None or (alone and contrast >= STRONG and gap[i] == 1 and .6 < max(w, h) / size[i].max() < 1.6):
                    m = vectors[int(k)] if memory[i] is None else .95 * memory[i] + .05 * vectors[int(k)]
                    memory[i] = m / np.linalg.norm(m)
                pos[i], size[i], seen[i] = c, .8 * size[i] + .2 * np.array([w, h]), t
                box = [x, y, w, h]
            else:
                box = [*(pred[i] - size[i]/2), *size[i]]
            out[i].append(dict(frame=ref["start"] + t, x=box[0] + box[2]/2, y=box[1] + box[3]/2, bbox=box, observed=i in took))
    return dict(engine="multicue", timing=dict(median_ms=0.), cars=[dict(id=i, samples=s) for i, s in enumerate(out)])


def main():
    data = []
    for p in map(Path, sys.argv[1:3]):
        ref = json.loads(p.read_text())
        data.append((ref, *detect(ref, p.parent / "multicue.npz")))
    show = lambda r: " ".join(f"{k} {r[k]:.3f}" for k in ("correct", "swapped", "wrong", "missed"))
    results = []
    for *w, limit in itertools.product((0, 1, 2), (0, 1), (0, 1, 2, 4), (.25, .35, .5, .7, 1.)):
        if sum(w):
            r = score(data[0][0], track(*data[0], *w, limit=limit))
            results.append((r["correct"], tuple(w), limit))
    results.sort(reverse=True)
    print("tune, best five (motion, IoU, appearance), limit:", results[:5])
    best, limit = results[0][1:]
    for name, w, kw in [("chosen", best, {}), ("never refuse", best, dict(limit=1.)), ("no appearance", (best[0] or 1, best[1], 0), {}), ("appearance only", (0, 0, 1), {}),
                        ("no low-score rescue", best, dict(rescue=False)), ("no memory protection", best, dict(protect=False))]:
        kw = {"limit": limit, **kw}
        print(f"{name:22s} {w}  tune: {show(score(data[0][0], track(*data[0], *w, **kw)))} | HELD-OUT: {show(score(data[1][0], track(*data[1], *w, **kw)))}", flush=True)


if __name__ == "__main__":
    main()
