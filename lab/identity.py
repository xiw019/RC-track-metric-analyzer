"""Check identities by paint colour, without ground truth.

Each selected car's hue-saturation histogram is learned from its first observed
frames. A car that is followed by the wrong body for a while shows a sustained
drop in similarity to its own reference and a rise towards another car's.

    python -m lab.identity runs/cup/tracks.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading

import cv2
import numpy as np

from src.core.frame_reader import tracking_frames

LEARN = 30        # observed frames per car for the reference
WINDOW = 30       # frames to average before judging
SWAP_MARGIN = .1  # another car's reference must be this much closer


def hist(image, bbox):
    x, y, w, h = map(int, bbox)
    # The inner half of the box: paint, not floor.
    x0, y0 = max(x + w // 4, 0), max(y + h // 4, 0)
    patch = image[y0:y0 + max(h // 2, 2), x0:x0 + max(w // 2, 2)]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Saturated pixels by hue, plus one bin for grey/white paint.
    sat = hsv[..., 1] > 60
    hue = np.bincount((hsv[..., 0][sat] // 10).ravel(), minlength=18).astype(np.float32)
    grey = np.array([np.count_nonzero(~sat)], np.float32)
    v = np.concatenate([hue, grey])
    return v / max(v.sum(), 1)


def similarity(a, b):
    return float(np.sqrt(a * b).sum())  # Bhattacharyya coefficient


def check(result: dict) -> dict:
    cars = result["cars"]
    n = len(cars)
    feats = [[] for _ in range(n)]  # (frame, hist) for observed samples
    with tracking_frames(Path(result["video"]), result["start"], result["end"], threading.Event(),
                         prefetch=True) as frames:
        for index, image in frames:
            k = index - result["start"]
            for i, c in enumerate(cars):
                r = c["samples"][k]
                if r["observed"]:
                    h = hist(image, r["bbox"])
                    if h is not None:
                        feats[i].append((index, h))
    refs = [np.mean([h for _, h in f[:LEARN]], axis=0) for f in feats]
    # How distinct are the cars at all? Similarity between references.
    distinct = [[round(similarity(refs[i], refs[j]), 2) for j in range(n)] for i in range(n)]
    suspects = []
    for i, f in enumerate(feats):
        own = np.array([similarity(h, refs[i]) for _, h in f])
        best_other = np.array([max((similarity(h, refs[j]), j) for j in range(n) if j != i) for _, h in f]) \
            if n > 1 else np.zeros((len(f), 2))
        frames = [fr for fr, _ in f]
        kernel = np.ones(WINDOW) / WINDOW
        own_s = np.convolve(own, kernel, "valid")
        other_s = np.convolve(best_other[:, 0], kernel, "valid") if n > 1 else own_s * 0
        bad = other_s > own_s + SWAP_MARGIN
        k = 0
        while k < len(bad):
            if bad[k]:
                e = k
                while e < len(bad) and bad[e]:
                    e += 1
                j = int(np.bincount(best_other[k:e + WINDOW, 1].astype(int)).argmax())
                suspects.append(dict(car=i, looks_like=j, start=frames[k], end=frames[min(e + WINDOW - 1, len(frames) - 1)],
                                     own=round(float(own_s[k:e].mean()), 2), other=round(float(other_s[k:e].mean()), 2)))
                k = e
            k += 1
    return dict(reference_similarity=distinct, suspects=suspects)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tracks", type=Path)
    a = p.parse_args()
    d = check(json.loads(a.tracks.read_text()))
    (a.tracks.parent / "identity.json").write_text(json.dumps(d, indent=1))
    print("reference similarity between cars (1 = same colours):")
    for row in d["reference_similarity"]:
        print("  ", row)
    print(f"{len(d['suspects'])} suspected identity periods")
    for s in d["suspects"][:20]:
        print("  ", s)


if __name__ == "__main__":
    main()
