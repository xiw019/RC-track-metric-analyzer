"""Detection recall of small, distant cars, by apparent size.

Truth: observed positions of a checked tracks.json. A detector finds a car if
one of its boxes has its centre within 0.6 body lengths. False positives are
detections inside the track mask that match no car.

  studio      traffic._Foreground regions (what TrafficTracker sees)
  loose       the same mask, with area/contrast limits relaxed for small bodies
  diff3       three-frame difference (motion only), connected components
  rfdetr@prior RF-DETR Small on the 192 px crop around the true position (upper bound
              for a detector that is told where to look)

    python -m lab.detect_bench runs/x/tracks.json --step 10
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from src.core.frame_reader import read_frames
from src.core.traffic import _Foreground
from src.core.rf_recovery import ort_detector

from .session import open_session
from .trackmask import track_mask


def loose_regions(fg: _Foreground, image):
    gray, gain, mask = fg.images(image)
    # Studio thresholds gain at a fixed level. Use a lower one and keep small bodies.
    m = (gain > 14).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    out = []
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if w * h < 12 or max(w, h) > 250 or w > 7 * h or h > 4 * w:
            continue
        out.append((x + w / 2, y + h / 2))
    return out


def diff3(prev, cur, nxt):
    g = [cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), (3, 3), 0) for i in (prev, cur, nxt)]
    d = cv2.min(cv2.absdiff(g[1], g[0]), cv2.absdiff(g[1], g[2]))
    m = cv2.dilate((d > 12).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    out = []
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if w * h < 12 or max(w, h) > 250:
            continue
        out.append((x + w / 2, y + h / 2))
    return out


def _band(lo, hi):
    return f"{lo}+ px" if hi >= 999 else f"{lo}-{hi} px"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tracks", type=Path)
    p.add_argument("--step", type=int, default=10)
    a = p.parse_args()
    r = json.loads(a.tracks.read_text())
    s = open_session(r["video"], r["start"], r["end"] - r["start"] + 1, r["boxes"])
    fg = _Foreground(s.background)
    mask = track_mask(s.background)
    bgg = [cv2.cvtColor(s.background, cv2.COLOR_BGR2GRAY)]
    predict = ort_detector.load_detector(coreml=ort_detector.coreml_supported())
    frames = list(range(r["start"] + 1, r["end"], a.step))
    rows = {m: [] for m in ("studio", "loose", "diff3", "rfdetr@prior")}
    fp = {m: [] for m in ("studio", "loose", "diff3")}
    for f in frames:
        prev, cur, nxt = read_frames(Path(r["video"]), [f - 1, f, f + 1])
        k = f - r["start"]
        truth = [(c["samples"][k]["x"], c["samples"][k]["y"], max(c["samples"][k]["bbox"][2:]))
                 for c in r["cars"] if c["samples"][k]["observed"]]
        dets = {"studio": [reg.point for reg in fg.extract(cur)], "loose": loose_regions(fg, cur),
                "diff3": diff3(prev, cur, nxt)}
        gray = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
        for x, y, L in truth:
            for m, d in dets.items():
                rows[m].append((L, any(math.dist(q, (x, y)) <= .6 * max(L, 10) for q in d)))
            hit = predict(cur, (x, y, 1), gray, bgg, multiple=False, threshold=.5)
            rows["rfdetr@prior"].append((L, bool(hit) and math.dist((hit["x"], hit["y"]), (x, y)) <= .6 * max(L, 10)))
        for m, d in dets.items():
            fp[m].append(sum(1 for q in d if mask[min(int(q[1]), mask.shape[0] - 1), min(int(q[0]), mask.shape[1] - 1)]
                             and not any(math.dist(q, (x, y)) <= 1.2 * max(L, 10) for x, y, L in truth)))
    sizes = np.array([L for L, _ in rows["studio"]])
    bands = [(0, 18), (18, 26), (26, 40), (40, 999)]
    print(f"{len(frames)} frames, {len(sizes)} car views")
    print(f"{'detector':14s}" + "".join(f"{_band(lo, hi):>12s}" for lo, hi in bands) + f"{'false/frame':>13s}")
    for m, v in rows.items():
        L = np.array([x for x, _ in v]); h = np.array([y for _, y in v])
        line = "".join(f"{h[(L >= lo) & (L < hi)].mean():12.3f}" for lo, hi in bands)
        print(f"{m:14s}{line}{np.mean(fp[m]) if m in fp else float('nan'):13.2f}")
    print("views per band:", [int(((sizes >= lo) & (sizes < hi)).sum()) for lo, hi in bands])


if __name__ == "__main__":
    main()
