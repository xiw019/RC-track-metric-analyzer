"""Estimate residual distortion in an encoded video of the printable chessboard."""

from __future__ import annotations

from math import ceil, isfinite
from pathlib import Path

import cv2
import numpy as np


_BOARD = (9, 6)  # inner corners, across and down
_MIN_VIEWS = 10
_MAX_VIEWS = 24
_MAX_SAMPLES = 96
_MAX_FRAMES = 1800


def _corners(frame: np.ndarray) -> np.ndarray | None:
    """Locate the pattern at low cost, then refine on the original pixels."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    scale = min(1.0, 800 / max(width, height))
    preview = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    found, points = cv2.findChessboardCornersSB(preview, _BOARD)
    if not found:
        return None
    points = (points.reshape(-1, 2) + 0.5) / scale - 0.5
    if cv2.contourArea(cv2.convexHull(points)) < 0.025 * width * height:
        return None
    grid = points.reshape(_BOARD[1], _BOARD[0], 2)
    spacing = min(np.linalg.norm(np.diff(grid, axis=i), axis=2).min() for i in (0, 1))
    if spacing < 8:
        return None
    radius = min(12, int(0.35 * spacing))
    refined = cv2.cornerSubPix(
        gray, points.copy(), (radius, radius), (-1, -1),
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if np.linalg.norm(refined - points, axis=1).max() > radius:
        return None
    return refined


def _sample(path: str | Path, size: tuple[int, int]) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Could not open the calibration video. Try a playable MP4 or MOV file.")
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        limit = min(int(count), _MAX_FRAMES) if isfinite(count) and count > 0 else _MAX_FRAMES
        stride = ceil(limit / _MAX_SAMPLES)
        views = []
        for index in range(limit):
            if not cap.grab():
                break
            if index % stride:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                raise ValueError("Could not decode the calibration video. Check the file or try H.264 encoding.")
            h, w = frame.shape[:2]
            if (w, h) != size:
                raise ValueError(
                    f"The calibration video is {w}×{h}. Record at {size[0]}×{size[1]} with the same "
                    "orientation, lens, zoom, and stabilization settings as the track video."
                )
            points = _corners(frame)
            if points is not None:
                views.append(points)
        return views
    finally:
        cap.release()


def _diverse_views(views: list[np.ndarray], size: tuple[int, int]) -> list[np.ndarray]:
    """Farthest-first sampling prevents pauses in the recording dominating the fit."""
    if len(views) < _MIN_VIEWS:
        raise ValueError(
            f"Detected {len(views)} of the {_MIN_VIEWS} clear checkerboard frames needed. "
            "Move the 10×7 checkerboard closer and keep its white border in view. "
            "Move slowly and avoid glare."
        )
    quads = np.asarray(views)[:, [0, _BOARD[0] - 1, -1, -_BOARD[0]]] / size
    chosen = []
    distance = np.full(len(views), np.inf)
    index = 0
    while len(chosen) < _MAX_VIEWS:
        chosen.append(views[index])
        # The detector can report the same board rotated by 180 degrees.
        for quad in (quads[index], np.roll(quads[index], 2, axis=0)):
            rms = np.sqrt(np.sum((quads - quad) ** 2, axis=2).mean(axis=1))
            distance = np.minimum(distance, rms)
        index = int(distance.argmax())
        if distance[index] < 0.025:
            break
    if len(chosen) < _MIN_VIEWS:
        raise ValueError(
            f"Detected {len(chosen)} of the {_MIN_VIEWS} distinct checkerboard views needed. "
            "Move the board to the center and all four corners. Vary its distance and tilt."
        )
    return chosen


def _fit(views: list[np.ndarray], size: tuple[int, int]) -> dict:
    # Unit squares suffice for intrinsics. Keep k3 fixed to limit extrapolation
    # outside the measured area, especially on digitally corrected phone video.
    grid = np.zeros((_BOARD[0] * _BOARD[1], 3), dtype=np.float32)
    grid[:, :2] = np.indices(_BOARD).T.reshape(-1, 2)
    tolerance = max(0.6, max(size) / 1600)
    for attempt in range(2):
        hull = cv2.convexHull(np.concatenate(views))
        if cv2.contourArea(hull) < 0.42 * size[0] * size[1]:
            raise ValueError(
                "The checkerboard covered too little of the frame. Pause at the center and each corner, "
                "keeping the white border visible."
            )
        rms, K, D, rotations, _, std, _, errors = cv2.calibrateCameraExtended(
            [grid] * len(views), views, size, None, None, flags=cv2.CALIB_FIX_K3,
        )
        errors = errors.ravel()
        if not np.isfinite(errors).all():
            raise ValueError("Calibration did not converge. Keep the board flat and record it from different angles.")
        cutoff = max(tolerance, 2 * np.median(errors))
        good = errors <= cutoff
        if attempt or good.all() or good.sum() < _MIN_VIEWS:
            break
        views = [v for v, keep in zip(views, good) if keep]

    normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in rotations])
    if np.linalg.norm(normals.std(axis=0)) < 0.10:
        raise ValueError(
            "The board angle varied too little. Tilt it about 20° left, right, up, and down. "
            "Keep the entire board visible."
        )
    if not isfinite(rms) or rms > tolerance or errors.max() > 2 * tolerance:
        raise ValueError(
            "Reprojection error is too high. Hold the camera steady and move the flat board slowly. "
            "Avoid glare and blur."
        )

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    w, h = size
    if not (
        np.isfinite(K).all() and np.isfinite(D).all()
        and 0.15 * max(size) < fx < 8 * max(size) and 0.9 * fx < fy < 1.1 * fx
        and abs(cx / w - 0.5) < 0.15 and abs(cy / h - 0.5) < 0.15
        and np.max(std[:2]) < 0.1 * fx
    ):
        raise ValueError(
            "Camera estimates are unstable. Lock the lens and zoom. "
            "Vary the board's tilt and distance near the edges of the frame."
        )

    # A small fit error near the center can still hide a fold near a corner.
    k1, k2, p1, p2, _ = D.ravel()
    r = np.linspace(0, np.hypot(max(cx, w - cx) / fx, max(cy, h - cy) / fy), 64)
    slope = 1 + 3 * k1 * r**2 + 5 * k2 * r**4
    if np.min(slope - 6 * np.hypot(p1, p2) * r) <= 0.05 or slope.max() > 5:
        raise ValueError(
            "Edge distortion estimates are unreliable. Move the board to all four corners "
            "and keep the same lens and stabilization settings."
        )
    return {
        "K": K.tolist(), "D": D.ravel().tolist(), "width": w, "height": h,
        "rms": float(rms), "views": len(views),
    }


def calibrate_video(path: str | Path, width: int, height: int) -> dict:
    """Fit OpenCV [k1, k2, p1, p2, k3] to a matching chessboard video."""
    size = (int(width), int(height))
    if min(size) <= 0:
        raise ValueError("Load a valid track video before calibrating the lens.")
    try:
        views = _diverse_views(_sample(path, size), size)
        return _fit(views, size)
    except cv2.error as exc:
        raise ValueError(
            "Calibration failed. Check that the video plays and clearly shows the entire board at different angles."
        ) from exc
