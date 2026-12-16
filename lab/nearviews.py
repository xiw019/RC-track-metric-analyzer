"""One row per car with its largest view every few seconds: identity is only legible up close.

    python -m lab.nearviews runs/x/tracks.json [--every 8]
"""
import argparse, json
from pathlib import Path
import cv2
import numpy as np
from src.core.frame_reader import read_frames

p = argparse.ArgumentParser(); p.add_argument("tracks", type=Path); p.add_argument("--every", type=float, default=8)
a = p.parse_args(); r = json.loads(a.tracks.read_text()); step = int(a.every * r["fps"]); picks = []
for c in r["cars"]:
    for k in range(0, len(c["samples"]), step):
        s = [x for x in c["samples"][k:k + step] if x["observed"]]
        if s:
            b = max(s, key=lambda x: min(x["bbox"][2] * x["bbox"][3], 9000)); picks.append((b["frame"], c["id"], k // step, b))
frames = sorted({q[0] for q in picks}); n = max(q[2] for q in picks) + 1; N = 110
grid = np.zeros((len(r["cars"]) * N, n * N, 3), np.uint8)
for i in range(0, len(frames), 12):
    for f, im in zip(frames[i:i + 12], read_frames(Path(r["video"]), frames[i:i + 12])):
        for _, c, j, b in (q for q in picks if q[0] == f):
            h = int(max(22, .6 * max(b["bbox"][2:]))); x, y = int(b["x"]), int(b["y"])
            im2 = cv2.copyMakeBorder(im, h, h, h, h, cv2.BORDER_REPLICATE)
            q = cv2.resize(im2[y:y + 2 * h, x:x + 2 * h], (N, N), interpolation=cv2.INTER_CUBIC)
            cv2.putText(q, f"{c} {(f - r['start']) / r['fps']:.0f}s", (3, 11), 0, .38, (0, 255, 255), 1)
            grid[c * N:(c + 1) * N, j * N:(j + 1) * N] = q
cv2.imwrite(str(a.tracks.parent / "near.jpg"), grid); print(a.tracks.parent / "near.jpg")
