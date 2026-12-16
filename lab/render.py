"""Crop the frames around diagnosis events into one sheet for visual review.

    python -m lab.render runs/cup/tracks.json --kinds teleport fast_return merged --limit 12
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .session import read_frame

COLORS = [(0, 255, 0), (0, 200, 255), (255, 120, 0), (255, 0, 255), (0, 0, 255), (255, 255, 0)]
CROP = 220


def panel(video, result, frame, car, label):
    img = read_frame(Path(video), frame)
    for c in result["cars"]:
        r = c["samples"][frame - result["start"]]
        x, y, w, h = map(int, r["bbox"])
        color = COLORS[c["id"] % len(COLORS)]
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2 if r["observed"] else 1)
        cv2.putText(img, f"{c['id']}{'' if r['observed'] else '?'}", (x, y - 4), 0, .6, color, 2)
    r = result["cars"][car]["samples"][frame - result["start"]]
    cx, cy = int(r["x"]), int(r["y"])
    H, W = img.shape[:2]
    x0, y0 = min(max(cx - CROP, 0), W - 2 * CROP), min(max(cy - CROP, 0), H - 2 * CROP)
    out = img[y0:y0 + 2 * CROP, x0:x0 + 2 * CROP].copy()
    cv2.putText(out, label, (6, 22), 0, .6, (255, 255, 255), 2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tracks", type=Path)
    p.add_argument("--kinds", nargs="*", default=["teleport", "fast_return", "merged"])
    p.add_argument("--limit", type=int, default=10)
    a = p.parse_args()
    result = json.loads(a.tracks.read_text())
    events = json.loads((a.tracks.parent / "diagnosis.json").read_text())["events"]
    events = [e for e in events if e["kind"] in a.kinds][:a.limit]
    rows = []
    for e in events:
        f = e["frame"]
        frames = [max(result["start"], f - e.get("gap", 0) - 2), max(result["start"], f - 1), f, min(result["end"], f + 3)]
        rows.append(np.hstack([panel(result["video"], result, k, e["car"],
                                     f"{e['kind']} car {e['car']} f{k}") for k in frames]))
    out = a.tracks.parent / "events.jpg"
    cv2.imwrite(str(out), np.vstack(rows))
    print(out)


if __name__ == "__main__":
    main()
