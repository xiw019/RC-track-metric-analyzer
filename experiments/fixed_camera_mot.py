"""Fast fixed-camera MOT baseline using median-background subtraction.

This is intentionally detector-agnostic plumbing with a cheap observation
source.  It produces an annotated video and CSV so future learned detectors can
be compared against the same association and export path.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.mot import Detection, MultiObjectTracker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=Path("mot_baseline.mp4"))
    parser.add_argument("--csv", type=Path, default=Path("mot_tracks.csv"))
    parser.add_argument("--scale", type=float, default=0.35)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--threshold", type=int, default=45)
    parser.add_argument("--min-area", type=float, default=20.0)
    parser.add_argument("--max-area", type=float, default=2500.0)
    parser.add_argument("--max-distance", type=float, default=120.0)
    parser.add_argument("--max-missed", type=int, default=18)
    parser.add_argument(
        "--track-max-gray",
        type=int,
        default=155,
        help="Only detect motion over dark track pixels in the background model",
    )
    parser.add_argument("--max-detections", type=int, default=8)
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip annotated-video encoding when benchmarking detection/tracking",
    )
    return parser.parse_args()


def video_info(path: Path) -> tuple[int, float, int, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    return count, fps, width, height


def build_median_background(path: Path, scale: float, samples: int) -> np.ndarray:
    count, _, _, _ = video_info(path)
    capture = cv2.VideoCapture(str(path))
    frames = []
    targets = set(
        np.linspace(0, max(0, count - 1), min(samples, count), dtype=int).tolist()
    )
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index in targets:
            frames.append(cv2.resize(frame, None, fx=scale, fy=scale))
        index += 1
    capture.release()
    if not frames:
        raise ValueError("No frames available for background estimation")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def appearance_histogram(
    frame: np.ndarray,
    foreground: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> np.ndarray | None:
    x, y, width, height = bbox
    roi = frame[y : y + height, x : x + width]
    mask = foreground[y : y + height, x : x + width]
    if roi.size == 0 or cv2.countNonZero(mask) < 4:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], mask, [12, 8], [0, 180, 0, 256])
    vector = histogram.reshape(-1).astype(np.float64)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-12 else None


def detect_motion(
    frame: np.ndarray,
    background: np.ndarray,
    track_mask: np.ndarray,
    scale: float,
    threshold: int,
    min_area: float,
    max_area: float,
    max_detections: int,
) -> tuple[list[Detection], np.ndarray]:
    small = cv2.resize(frame, None, fx=scale, fy=scale)
    difference = cv2.absdiff(small, background)
    gray = cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)
    _, foreground = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel, iterations=2)
    foreground = cv2.bitwise_and(foreground, track_mask)

    contours, _ = cv2.findContours(
        foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    candidates: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if min_area <= area <= max_area:
            candidates.append((area, contour))
    candidates.sort(key=lambda item: item[0], reverse=True)

    detections: list[Detection] = []
    inv_scale = 1.0 / scale
    for area, contour in candidates[:max_detections]:
        x, y, width, height = cv2.boundingRect(contour)
        if width < 3 or height < 3:
            continue
        fill_ratio = area / float(width * height)
        aspect = width / float(height)
        if fill_ratio < 0.2 or aspect > 6.0 or aspect < 1.0 / 6.0:
            continue
        appearance = appearance_histogram(small, foreground, (x, y, width, height))
        bbox = (
            x * inv_scale,
            y * inv_scale,
            width * inv_scale,
            height * inv_scale,
        )
        # The lower centre is a better homography anchor than mask centroid.
        point = ((x + width / 2.0) * inv_scale, (y + height) * inv_scale)
        detections.append(
            Detection(
                point=point,
                bbox=bbox,
                appearance=appearance,
                confidence=min(1.0, area / max(min_area * 4.0, 1.0)),
            )
        )
    return detections, foreground


def colour(track_id: int) -> tuple[int, int, int]:
    palette = [(66, 135, 245), (76, 194, 114), (232, 95, 87), (191, 91, 212)]
    return palette[(track_id - 1) % len(palette)]


def main() -> None:
    args = parse_args()
    if not 0 < args.scale <= 1:
        raise ValueError("--scale must be in (0, 1]")
    count, fps, width, height = video_info(args.video)
    background_started = time.perf_counter()
    background = build_median_background(args.video, args.scale, args.samples)
    print(
        f"Background model: {time.perf_counter() - background_started:.2f}s "
        f"from {args.samples} samples"
    )
    background_gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    _, track_mask = cv2.threshold(
        background_gray, args.track_max_gray, 255, cv2.THRESH_BINARY_INV
    )
    track_mask = cv2.morphologyEx(
        track_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        iterations=2,
    )
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(track_mask)
    if component_count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        track_mask = np.where(labels == largest, 255, 0).astype(np.uint8)
        track_mask = cv2.dilate(
            track_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=1,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(
            str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
    tracker = MultiObjectTracker(
        max_missed=args.max_missed,
        min_hits=3,
        max_distance=args.max_distance,
        appearance_weight=0.9,
    )
    capture = cv2.VideoCapture(str(args.video))
    rows: list[dict[str, object]] = []
    trails: dict[int, list[tuple[int, int]]] = {}
    started = time.perf_counter()
    frame_idx = 0
    detection_count = 0
    peak_detections = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        detections, _ = detect_motion(
            frame,
            background,
            track_mask,
            args.scale,
            args.threshold,
            args.min_area,
            args.max_area,
            args.max_detections,
        )
        detection_count += len(detections)
        peak_detections = max(peak_detections, len(detections))
        views = tracker.update(detections, frame_idx)
        for view in views:
            if not view.confirmed:
                continue
            x, y = (int(round(view.point[0])), int(round(view.point[1])))
            track_colour = colour(view.track_id)
            trails.setdefault(view.track_id, []).append((x, y))
            trails[view.track_id] = trails[view.track_id][-90:]
            if len(trails[view.track_id]) > 1:
                cv2.polylines(
                    frame,
                    [np.asarray(trails[view.track_id], dtype=np.int32)],
                    False,
                    track_colour,
                    2,
                    cv2.LINE_AA,
                )
            if view.bbox is not None and view.missed == 0:
                bx, by, bw, bh = map(int, view.bbox)
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), track_colour, 2)
            cv2.circle(frame, (x, y), 5, track_colour, -1, cv2.LINE_AA)
            label = f"ID {view.track_id}" + (f" predicted {view.missed}" if view.missed else "")
            cv2.putText(
                frame,
                label,
                (x + 7, y - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                track_colour,
                2,
                cv2.LINE_AA,
            )
            rows.append(
                {
                    "frame_idx": frame_idx,
                    "time_s": frame_idx / fps,
                    "track_id": view.track_id,
                    "x_px": view.point[0],
                    "y_px": view.point[1],
                    "observed": int(view.missed == 0),
                    "missed_frames": view.missed,
                    "confidence": view.confidence if view.missed == 0 else 0.0,
                }
            )
        cv2.putText(
            frame,
            f"detections {len(detections)} | tracks {len(views)}",
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if writer is not None:
            writer.write(frame)
        frame_idx += 1

    capture.release()
    if writer is not None:
        writer.release()
    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "frame_idx",
            "time_s",
            "track_id",
            "x_px",
            "y_px",
            "observed",
            "missed_frames",
            "confidence",
        ]
        csv_writer = csv.DictWriter(handle, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    elapsed = time.perf_counter() - started
    print(f"Processed {frame_idx}/{count} frames in {elapsed:.2f}s ({frame_idx / elapsed:.1f} FPS)")
    print(
        f"Detections/frame: {detection_count / max(1, frame_idx):.1f} average, "
        f"{peak_detections} peak"
    )
    if writer is not None:
        print(f"Annotated video: {args.output.resolve()}")
    print(f"Track CSV: {args.csv.resolve()}")


if __name__ == "__main__":
    main()
