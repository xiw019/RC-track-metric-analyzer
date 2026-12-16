"""Estimate camera movement against a reference frame.

Cars are small, so the floor, rails and walls dominate a feature match. A
RANSAC homography from ORB matches maps each frame onto the reference.

    python -m lab.camera VIDEO --start 6000 --frames 7200 --step 30
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .session import read_frame
from src.core.frame_reader import read_frames


class Registrar:
    def __init__(self, reference: np.ndarray, features: int = 3000, scale: float = .5):
        self.scale = scale
        self.orb = cv2.ORB_create(features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.kp, self.des = self.orb.detectAndCompute(self._gray(reference), None)
        h, w = reference.shape[:2]
        self.corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)

    def _gray(self, image):
        g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def to_reference(self, image: np.ndarray) -> tuple[np.ndarray | None, int]:
        """Homography from image pixels to reference pixels, and its inlier count."""
        kp, des = self.orb.detectAndCompute(self._gray(image), None)
        if des is None or len(kp) < 20:
            return None, 0
        matches = self.matcher.match(des, self.des)
        if len(matches) < 20:
            return None, 0
        src = np.float32([kp[m.queryIdx].pt for m in matches]) / self.scale
        dst = np.float32([self.kp[m.trainIdx].pt for m in matches]) / self.scale
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        return H, int(mask.sum()) if mask is not None else 0

    def shift(self, H) -> float:
        """Mean corner displacement in pixels."""
        moved = cv2.perspectiveTransform(self.corners, H)
        return float(np.linalg.norm(moved - self.corners, axis=2).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--frames", type=int, default=3600)
    p.add_argument("--step", type=int, default=30)
    a = p.parse_args()
    reg = Registrar(read_frame(a.video, a.start))
    from .session import metadata
    last = metadata(a.video)['frames'] - 2
    idx = list(range(a.start, min(a.start + a.frames, last), a.step))
    for i, image in zip(idx, read_frames(a.video, idx)):
        H, inliers = reg.to_reference(image)
        print(f"frame {i}  shift {reg.shift(H) if H is not None else float('nan'):7.1f} px  inliers {inliers}")


if __name__ == "__main__":
    main()
