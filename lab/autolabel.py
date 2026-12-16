"""Tracker-independent reference for single-car videos.

Every STEP frames, scan the whole track with RF-DETR crops and keep the best
moving detection. No tracker output or position prior is used. Frames without
a confident detection stay unlabelled, so this measures correctness and
recall on labelled frames only, and is biased to views RF-DETR can see.

    python -m lab.autolabel VIDEO --start 30 --step 20 --out runs/labels.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.core.frame_reader import median_background, read_frames
from src.core.rf_recovery import ort_detector

from .session import metadata
from .trackmask import track_mask


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--start", type=int, default=30)
    p.add_argument("--step", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    m = metadata(a.video)
    last = m["frames"] - 3
    bg = median_background(read_frames(a.video, np.linspace(a.start, last, 9, dtype=int)))
    mask = track_mask(bg)
    cv2.imwrite(str(a.out.with_suffix(".mask.jpg")), np.where(mask[..., None] > 0, bg, bg // 4))
    gbg = [cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)]
    predict = ort_detector.load_detector(coreml=ort_detector.coreml_supported())
    h, w = mask.shape
    centres = [(x, y) for y in range(64, h, 128) for x in range(64, w, 128)
               if mask[max(0, y - 64):y + 64, max(0, x - 64):x + 64].any()]
    labels = []
    frames = list(range(a.start, last, a.step))
    for i in range(0, len(frames), 20):
        for f, img in zip(frames[i:i + 20], read_frames(a.video, frames[i:i + 20])):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            hits = []
            for x, y in centres:
                hits += [d for d in predict(img, (x, y, 10), gray, gbg, multiple=True, threshold=.6)
                         if mask[min(int(d["y"]), h - 1), min(int(d["x"]), w - 1)]]
            if hits:
                b = max(hits, key=lambda d: d["score"])
                labels.append(dict(frame=f, **b))
    a.out.write_text(json.dumps(dict(video=str(a.video), frames=len(frames), labels=labels)))
    print(a.video.name, f"{len(labels)}/{len(frames)} frames labelled, {len(centres)} crops each")


if __name__ == "__main__":
    main()
