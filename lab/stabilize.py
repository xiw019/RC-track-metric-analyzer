"""Camera motion compensation: warp each frame onto a reference frame.

ORB features on a half-size image, matched to the reference, give a RANSAC
homography every KEY frames. Between them, sparse optical flow from the
previous frame updates it cheaply. Cars are small, so the floor, rails and
walls dominate both estimates.
"""
from __future__ import annotations

import cv2
import numpy as np

from .camera import Registrar

KEY = 10


class Stabilizer:
    def __init__(self, reference: np.ndarray):
        self.reg = Registrar(reference)
        self.size = reference.shape[1], reference.shape[0]
        self.H = np.eye(3)
        self.count = 0
        self.prev = None
        self.prev_pts = None

    def _flow(self, gray):
        """Homography from the previous frame to this one, from tracked corners."""
        if self.prev is None or self.prev_pts is None or len(self.prev_pts) < 30:
            return None
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.prev_pts, None, winSize=(21, 21), maxLevel=3)
        ok = st.ravel() == 1
        if ok.sum() < 30:
            return None
        H, mask = cv2.findHomography(nxt[ok], self.prev_pts[ok], cv2.RANSAC, 2.0)
        return H

    def warp(self, image):
        """Return the frame in reference coordinates and the homography back to the frame."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        H = None
        if self.count % KEY == 0:
            H, inliers = self.reg.to_reference(image)
            if inliers < 40:
                H = None
        if H is None:
            step = self._flow(gray)  # current -> previous
            H = self.H @ step if step is not None else self.H
        self.H = H
        self.count += 1
        self.prev = gray
        self.prev_pts = cv2.goodFeaturesToTrack(gray, 300, .01, 12)
        warped = cv2.warpPerspective(image, H, self.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return warped, np.linalg.inv(H)

    @staticmethod
    def to_frame(back, point, bbox):
        x, y, w, h = bbox
        pts = np.float32([point, (x, y), (x + w, y + h)]).reshape(-1, 1, 2)
        p, a, b = cv2.perspectiveTransform(pts, back).reshape(-1, 2)
        return (float(p[0]), float(p[1])), (float(a[0]), float(a[1]), float(b[0] - a[0]), float(b[1] - a[1]))
