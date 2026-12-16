"""Does a per-car embedding get better the longer the car runs?

Train only on the past [0, T] of a clip and test on a fixed later part, so
more training time is the only difference. Test unit: a 0.5 s tracklet.
far = smallest 30 % of views. Labels are the tracker's identities.

    python -m lab.reid_online runs/x/tracks.json --background runs/bg.npy
"""
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from . import reid_bench as B

_read = B.read_frames
def _chunked(video, frames, n=24):
    for i in range(0, len(frames), n):
        yield from _read(video, frames[i:i + n])
B.read_frames = _chunked

p = argparse.ArgumentParser(); p.add_argument("tracks", type=Path); p.add_argument("--background", type=Path, required=True)
p.add_argument("--test-from", type=float, default=65); a = p.parse_args()
r = json.loads(a.tracks.read_text()); cache = a.tracks.parent / "online_feats.npz"
if not cache.exists():
    it = B.collect(r, np.load(a.background), 6)
    X = np.hstack([B._unit(np.stack([B.studio_describe(i) for i in it])),
                   B._unit(B.Dino()([i["aligned"] for i in it], [i["aligned_mask"] for i in it]))]).astype(np.float32)
    np.savez(cache, X=X, car=[i["car"] for i in it], t=[(i["frame"] - r["start"]) / r["fps"] for i in it], size=[i["size"] for i in it])
d = np.load(cache); X, car, t, size = d["X"], d["car"], d["t"], d["size"]; ids = np.unique(car)
far, near = size <= np.quantile(size, .3), size >= np.quantile(size, .6)
fit = lambda tr, y: LogisticRegression(max_iter=2000, C=1.).fit(X[tr], y[tr])
logp = lambda m, q: np.log(np.maximum(m.predict_proba(X[q]), 1e-9))

def score(lp, q):
    """lp: log score per view of q, pooled over 0.5 s tracklets."""
    key = car[q] * 100000 + (t[q] * 2).astype(int); ok = [ids[lp[key == k].sum(0).argmax()] == k // 100000 for k in np.unique(key)]
    return np.mean(ok), len(ok)
test = t >= a.test_from; qs = [test & far, test]
def line(name, f): print(f"{name:44s}" + "".join("   %.3f (%d)" % score(f(q), q) for q in qs), flush=True)
print(a.tracks.parent.name, len(X), "views;  far tracklets | all tracklets")
def centroid(tr):
    c = B._unit(np.stack([X[tr & (car == i)].mean(0) for i in ids])); return lambda q: B._unit(X[q]) @ c.T
line("selection only (first 1 s), centroid", centroid(t < 1))
for T in (5, 10, 20, 40, 60):
    tr = t < T
    line(f"{T:2d} s  centroid", centroid(tr)); m = fit(tr, car); line(f"{T:2d} s  learned head, all views", lambda q: logp(m, q))
    if len(np.unique(car[tr & near])) == len(ids):
        m2 = fit(tr & near, car); line(f"{T:2d} s  learned head, near views only", lambda q: logp(m2, q))
# Pollution: the tracker swaps the two most confusable cars for the last part of training.
c = B._unit(np.stack([X[(t < 60) & (car == i)].mean(0) for i in ids])); s = c @ c.T - 2 * np.eye(len(ids)); i, j = np.unravel_index(s.argmax(), s.shape)
print("most similar cars:", ids[i], ids[j])
for frac in (.1, .25, .5):
    y = car.copy(); late = (t < 60) & (t >= 60 * (1 - frac)); y[late & (car == ids[i])] = ids[j]; y[late & (car == ids[j])] = ids[i]
    m = fit(t < 60, y); line(f"60 s, swapped for last {frac:.0%}: learn blindly", lambda q: logp(m, q))
    keep = t < 10; rejected = 0  # clean start, then accept a pass only if its own views agree
    g = fit(keep, y)
    for T in range(10, 60, 5):
        block = (t >= T) & (t < T + 5)
        for k in ids:
            for b in range(T * 2, T * 2 + 10, 4):
                v = block & (y == k) & (t * 2 >= b) & (t * 2 < b + 4)
                if v.any():
                    if ids[logp(g, v).sum(0).argmax()] == k: keep = keep | v
                    else: rejected += 1
        g = fit(keep, y)
    line(f"60 s, swapped for last {frac:.0%}: gated ({rejected} rejected)", lambda q: logp(g, q))
