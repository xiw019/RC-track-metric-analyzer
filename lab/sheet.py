"""Crop every car at a few frames, one row per frame, to check identities by eye.

    python -m lab.sheet runs/x/tracks.json --every 120 --out runs/x/sheet.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.core.frame_reader import read_frames


def sheet(result: dict, frames: list[int], half=60, cell=150) -> np.ndarray:
    images = read_frames(Path(result["video"]), frames)
    rows = []
    for f, img in zip(frames, images):
        H, W = img.shape[:2]
        cells = []
        for c in result["cars"]:
            s = next((x for x in c["samples"] if x["frame"] == f), None)
            if s is None:
                cells.append(np.zeros((cell, cell, 3), np.uint8))
                continue
            cx, cy = int(s["x"]), int(s["y"])
            x, y, w, h = map(int, s["bbox"])
            im = img.copy()
            cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 0) if s["observed"] else (0, 0, 255), 1)
            x0, y0 = min(max(cx - half, 0), W - 2 * half), min(max(cy - half, 0), H - 2 * half)
            crop = cv2.resize(im[y0:y0 + 2 * half, x0:x0 + 2 * half], (cell, cell), interpolation=cv2.INTER_NEAREST)
            cv2.putText(crop, f"{c['id']}{'' if s['observed'] else ' lost'}", (3, 14), 0, .45, (255, 255, 255), 1)
            cells.append(crop)
        label = np.zeros((cell, 70, 3), np.uint8)
        cv2.putText(label, f"{(f - result['start']) / result['fps']:.0f}s", (4, cell // 2), 0, .55, (255, 255, 255), 1)
        rows.append(np.hstack([label] + cells))
    return np.vstack(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tracks", type=Path)
    p.add_argument("--every", type=int, default=120)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    r = json.loads(a.tracks.read_text())
    frames = sorted({s["frame"] for s in r["cars"][0]["samples"]})[::max(1, a.every // r.get("stride", 1))]
    out = a.out or a.tracks.parent / "sheet.jpg"
    cv2.imwrite(str(out), sheet(r, frames))
    print(out)


if __name__ == "__main__":
    main()
