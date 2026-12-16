"""Which appearance embedding re-identifies small, distant, rotated cars?

From a checked tracks.json, crop each car every STEP frames. Gallery: large
(near) views. Queries: small (far) views. Each query is assigned to the car
whose gallery centroid is most similar. Report accuracy by apparent size.

Embeddings
  hsv          hue/saturation histogram of the box centre
  describe     Studio's reid.describe: colour bins + paint layout on the body axis, foreground only
  dino         DINOv2-small CLS token of a square crop scaled to 1.6 body lengths
  dino-mask    DINOv2 patch tokens averaged over the foreground mask (background subtraction)
  dino-align   as dino-mask, after rotating the crop so travel direction is horizontal
  *+probe      a logistic regression trained on this race's near views (per-recording ReID head)

    python -m lab.reid_bench runs/x/tracks.json --background runs/bg.npy
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from src.core.frame_reader import read_frames
from src.core.reid import describe

STEP = 3
MIN_SEPARATION_S = 1.0


def collect(result, background, step=STEP):
    cars = result["cars"]
    n = len(cars[0]["samples"])
    frames = [cars[0]["samples"][k]["frame"] for k in range(0, n, step)]
    bg = background.astype(np.int16)
    items = []
    for f, image in zip(frames, read_frames(Path(result["video"]), frames)):
        k = f - result["start"]
        fg = (np.abs(image.astype(np.int16) - bg).sum(axis=2) > 45).astype(np.uint8)
        others = [(c["samples"][k]["x"], c["samples"][k]["y"]) for c in cars if c["samples"][k]["observed"]]
        for c in cars:
            s = c["samples"][k]
            if not s["observed"]:
                continue
            L = max(s["bbox"][2:])
            # Skip views where another car overlaps: their labels are not reliable.
            if sum(math.dist(o, (s["x"], s["y"])) < 1.5 * L for o in others) > 1:
                continue
            a, b = max(0, k - 3), min(n - 1, k + 3)
            p, q = c["samples"][a], c["samples"][b]
            heading = math.degrees(math.atan2(q["y"] - p["y"], q["x"] - p["x"])) if (p["observed"] and q["observed"]) else 0.
            items.append(dict(car=c["id"], frame=f, size=L, heading=heading,
                              image=_crop(image, s, L, 0.), mask=_crop(fg, s, L, 0.),
                              aligned=_crop(image, s, L, heading), aligned_mask=_crop(fg, s, L, heading),
                              box=_box(image, s), box_mask=_box(fg, s)))
    return items


def _crop(image, s, L, angle, side=112, extent=1.6):
    """Square window of `extent` body lengths, rotated by -angle, resized to side px."""
    cx, cy = s["x"], s["y"]
    scale = side / (extent * L)
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    M[:, 2] += (side / 2 - cx, side / 2 - cy)
    interp = cv2.INTER_NEAREST if image.ndim == 2 else cv2.INTER_LINEAR
    return cv2.warpAffine(image, M, (side, side), flags=interp, borderMode=cv2.BORDER_REFLECT)


def _box(image, s):
    x, y, w, h = (int(round(v)) for v in s["bbox"])
    x, y = max(x, 0), max(y, 0)
    return image[y:y + max(h, 2), x:x + max(w, 2)].copy()


# Embeddings ------------------------------------------------------------------

def hsv_hist(it):
    patch = it["box"]
    h, w = patch.shape[:2]
    patch = patch[h // 4:h - h // 4 or h, w // 4:w - w // 4 or w]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1] > 60
    v = np.concatenate([np.bincount((hsv[..., 0][sat] // 10).ravel(), minlength=18), [np.count_nonzero(~sat)]])
    v = np.sqrt(v / max(v.sum(), 1))
    return v.astype(np.float32)


def studio_describe(it):
    return describe(it["box"], it["box_mask"] > 0)


class Dino:
    def __init__(self, model_id="facebook/dinov2-small"):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.model = AutoModel.from_pretrained(model_id).eval()
        self.mean = np.array([.485, .456, .406], np.float32)
        self.std = np.array([.229, .224, .225], np.float32)

    def __call__(self, crops, masks=None, batch=64):
        torch = self.torch
        out = []
        for i in range(0, len(crops), batch):
            x = np.stack([(c[..., ::-1].astype(np.float32) / 255 - self.mean) / self.std for c in crops[i:i + batch]])
            with torch.inference_mode():
                h = self.model(pixel_values=torch.from_numpy(x.transpose(0, 3, 1, 2))).last_hidden_state.numpy()
            cls, patches = h[:, 0], h[:, 1:]
            if masks is None:
                out.append(cls)
                continue
            g = int(math.sqrt(patches.shape[1]))
            w = np.stack([cv2.resize(m[i0].astype(np.float32), (g, g), interpolation=cv2.INTER_AREA).ravel()
                          for i0, m in [(k, masks) for k in range(i, min(i + batch, len(crops)))]])
            w = w + 1e-3
            out.append((patches * w[..., None]).sum(1) / w.sum(1, keepdims=True))
        return np.concatenate(out)


# Evaluation ------------------------------------------------------------------

def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def evaluate(X, items, fps, near_q=.6, far_q=.3, probe=False, window_s=0.):
    size = np.array([it["size"] for it in items])
    car = np.array([it["car"] for it in items])
    frame = np.array([it["frame"] for it in items])
    near, far = size >= np.quantile(size, near_q), size <= np.quantile(size, far_q)
    mid = ~near & ~far
    X = _unit(X.astype(np.float32))
    ids = np.unique(car)
    res = {}
    for name, q in (("far", far), ("mid", mid), ("near", near)):
        hits = []
        for i in np.flatnonzero(q):
            g = near & (np.abs(frame - frame[i]) > MIN_SEPARATION_S * fps)
            # A tracklet: views of this passage within window_s, pooled.
            pool = q & (car == car[i]) & (np.abs(frame - frame[i]) <= window_s * fps / 2)
            xq = _unit(X[pool].mean(0, keepdims=True)) if window_s else X[i:i + 1]
            if probe:
                clf = _probe(X[g], car[g])
                pred = ids[int(np.argmax(np.log(np.maximum(_proba(clf, X[pool] if window_s else xq), 1e-9)).sum(0)))]
            else:
                cent = _unit(np.stack([X[g & (car == c)].mean(0) for c in ids]))
                pred = ids[int(np.argmax(cent @ xq[0]))]
            hits.append(pred == car[i])
        res[name] = round(float(np.mean(hits)), 3) if hits else None
    res["n_far"] = int(far.sum())
    return res


_probe_cache = {}


def _probe(Xg, yg):
    from sklearn.linear_model import LogisticRegression
    key = (len(Xg), float(Xg.sum()))
    if key not in _probe_cache:
        _probe_cache.clear()
        _probe_cache[key] = LogisticRegression(max_iter=2000, C=1.).fit(Xg, yg)
    return _probe_cache[key]


def _proba(clf, X):
    return clf.predict_proba(X)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tracks", type=Path)
    p.add_argument("--background", type=Path, required=True)
    p.add_argument("--step", type=int, default=STEP)
    a = p.parse_args()
    result = json.loads(a.tracks.read_text())
    items = collect(result, np.load(a.background), a.step)
    sizes = np.array([it["size"] for it in items])
    print(f"{len(items)} views, body length px: far<= {np.quantile(sizes, .3):.0f}, near>= {np.quantile(sizes, .6):.0f}, "
          f"min {sizes.min():.0f}, max {sizes.max():.0f}")
    cache = a.tracks.parent / "reid_feats.npz"
    if cache.exists():
        feats = dict(np.load(cache))
        return report(feats, items, result)
    feats = {"hsv": np.stack([hsv_hist(i) for i in items]),
             "describe": np.stack([studio_describe(i) for i in items])}
    dino = Dino()
    feats["dino"] = dino([i["image"] for i in items])
    feats["dino-mask"] = dino([i["image"] for i in items], [i["mask"] for i in items])
    feats["dino-align"] = dino([i["aligned"] for i in items], [i["aligned_mask"] for i in items])
    feats["describe+dino-align"] = np.hstack([_unit(feats["describe"]), _unit(feats["dino-align"])])
    np.savez(cache, **feats)
    report(feats, items, result)


def report(feats, items, result):
    fps = result["fps"]
    print(f"{'embedding':26s} {'far':>6s} {'mid':>6s} {'near':>6s}   (accuracy, chance = {1 / len(result['cars']):.2f})")
    for name, X in feats.items():
        for probe in (False, True):
            r = evaluate(X, items, fps, probe=probe)
            t = evaluate(X, items, fps, probe=probe, window_s=.5)
            print(f"{name + ('+probe' if probe else ''):26s} {r['far']:6.3f} {r['mid']:6.3f} {r['near']:6.3f}"
                  f"   tracklet 0.5 s: {t['far']:6.3f} {t['mid']:6.3f} {t['near']:6.3f}")


if __name__ == "__main__":
    main()
