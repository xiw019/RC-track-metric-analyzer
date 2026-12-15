"""Track a selected RC car with CSRT plus automatic occlusion recovery."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.hybrid_tracker import HybridSingleObjectTracker, HybridTrackSample


def parse_values(value: str, count: int, name: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in value.split(","))
    if len(values) != count:
        raise argparse.ArgumentTypeError(f"{name} requires {count} comma-separated integers")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Video file or extracted-frame directory")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--bbox", help="Initial x,y,width,height around the selected car")
    selection.add_argument("--point", help="Initial x,y click; uses --box-size around it")
    parser.add_argument("--box-size", default="30,20", help="Width,height used with --point")
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--fps", type=float, default=30.0, help="Frame-directory FPS")
    parser.add_argument("--reacquire-delay", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("hybrid_selected_car.mp4"))
    parser.add_argument("--csv", type=Path, default=Path("hybrid_selected_car.csv"))
    parser.add_argument("--reference", type=Path, help="Optional frame_idx,x_px,y_px reference CSV")
    parser.add_argument("--no-video", action="store_true")
    return parser.parse_args()


def video_info(path: Path) -> tuple[int, float, int, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    info = (
        int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        float(capture.get(cv2.CAP_PROP_FPS)) or 30.0,
        int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    capture.release()
    return info


def frame_paths(path: Path) -> list[Path]:
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(item for item in path.iterdir() if item.suffix.lower() in extensions)


def source_info(path: Path, directory_fps: float) -> tuple[int, float, int, int]:
    if path.is_file():
        return video_info(path)
    paths = frame_paths(path)
    if not paths:
        raise ValueError(f"No image frames found in: {path}")
    first = cv2.imread(str(paths[0]))
    if first is None:
        raise ValueError(f"Cannot read frame: {paths[0]}")
    return len(paths), directory_fps, first.shape[1], first.shape[0]


def iter_frames(path: Path):
    if path.is_dir():
        for item in frame_paths(path):
            frame = cv2.imread(str(item))
            if frame is not None:
                yield frame
        return
    capture = cv2.VideoCapture(str(path))
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        yield frame
    capture.release()


def build_median_background(path: Path, frame_count: int, samples: int) -> np.ndarray:
    frames = []
    targets = set(
        np.linspace(0, max(0, frame_count - 1), min(samples, frame_count), dtype=int)
    )
    if path.is_dir():
        paths = frame_paths(path)
        frames = [cv2.imread(str(paths[frame_idx])) for frame_idx in sorted(targets)]
        frames = [frame for frame in frames if frame is not None]
        if not frames:
            raise ValueError("No frames available for background estimation")
        return np.median(np.stack(frames), axis=0).astype(np.uint8)
    for frame_idx, frame in enumerate(iter_frames(path)):
        if frame_idx in targets:
            frames.append(frame)
    if not frames:
        raise ValueError("No frames available for background estimation")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def initial_bbox(args: argparse.Namespace) -> tuple[int, int, int, int]:
    if args.bbox:
        x, y, width, height = parse_values(args.bbox, 4, "--bbox")
    else:
        center_x, center_y = parse_values(args.point, 2, "--point")
        width, height = parse_values(args.box_size, 2, "--box-size")
        x, y = round(center_x - width / 2), round(center_y - height / 2)
    if width <= 0 or height <= 0:
        raise ValueError("Initial box dimensions must be positive")
    return x, y, width, height


def draw_sample(frame: np.ndarray, sample: HybridTrackSample) -> None:
    colours = {
        "initialized": (66, 194, 114),
        "tracked": (66, 194, 114),
        "reacquired": (0, 215, 255),
        "candidate": (0, 215, 255),
        "predicted": (87, 95, 232),
    }
    colour = colours[sample.state]
    x, y, width, height = (int(round(value)) for value in sample.bbox)
    cv2.rectangle(frame, (x, y), (x + width, y + height), colour, 2)
    point = tuple(int(round(value)) for value in sample.point)
    cv2.circle(frame, point, 4, colour, -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        sample.state,
        (point[0] + 7, point[1] - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        colour,
        2,
        cv2.LINE_AA,
    )


def report_reference(rows: list[HybridTrackSample], path: Path) -> None:
    with path.open(newline="") as handle:
        reference = {
            int(row["frame_idx"]): (float(row["x_px"]), float(row["y_px"]))
            for row in csv.DictReader(handle)
        }
    errors = [math.dist(sample.point, reference[sample.frame_idx]) for sample in rows if sample.frame_idx in reference]
    if not errors:
        print("Reference comparison: no matching frame indices")
        return
    ordered = sorted(errors)
    p90 = ordered[round((len(ordered) - 1) * 0.9)]
    within_30 = sum(error <= 30 for error in errors)
    within_50 = sum(error <= 50 for error in errors)
    print(f"Reference matches: {len(errors)}/{len(reference)}")
    print(f"Median error: {statistics.median(errors):.2f}px")
    print(f"P90 error: {p90:.2f}px")
    print(f"Within 30px: {within_30}/{len(errors)} ({100 * within_30 / len(errors):.1f}%)")
    print(f"Within 50px: {within_50}/{len(errors)} ({100 * within_50 / len(errors):.1f}%)")


def main() -> None:
    args = parse_args()
    frame_count, fps, width, height = source_info(args.source, args.fps)
    setup_started = time.perf_counter()
    background = build_median_background(args.source, frame_count, args.samples)
    setup_seconds = time.perf_counter() - setup_started

    frames = iter(iter_frames(args.source))
    first_frame = next(frames, None)
    if first_frame is None:
        raise ValueError(f"Cannot read first frame: {args.source}")
    tracker = HybridSingleObjectTracker(
        first_frame,
        initial_bbox(args),
        background,
        reacquire_delay=args.reacquire_delay,
    )

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    if not args.no_video:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )

    rows = [tracker.initial_sample]
    if writer is not None:
        draw_sample(first_frame, rows[0])
        writer.write(first_frame)
    tracking_started = time.perf_counter()
    for frame_idx, frame in enumerate(frames, 1):
        sample = tracker.update(frame, frame_idx)
        rows.append(sample)
        if writer is not None:
            draw_sample(frame, sample)
            writer.write(frame)
    tracking_seconds = time.perf_counter() - tracking_started
    if writer is not None:
        writer.release()

    with args.csv.open("w", newline="") as handle:
        output = csv.writer(handle)
        output.writerow(
            [
                "frame_idx",
                "x_px",
                "y_px",
                "ground_x_px",
                "ground_y_px",
                "state",
                "observed",
            ]
        )
        for sample in rows:
            _, _, _, box_height = sample.bbox
            output.writerow(
                [
                    sample.frame_idx,
                    sample.point[0],
                    sample.point[1],
                    sample.point[0],
                    sample.point[1] + box_height / 2.0,
                    sample.state,
                    int(sample.observed),
                ]
            )

    total_seconds = setup_seconds + tracking_seconds
    print(f"Frames: {len(rows)}")
    print(f"Background setup: {setup_seconds:.3f}s")
    print(f"Tracking: {tracking_seconds:.3f}s ({max(0, len(rows)-1) / tracking_seconds:.2f} FPS)")
    print(f"End to end: {total_seconds:.3f}s ({len(rows) / total_seconds:.2f} FPS)")
    print(f"Reacquisition attempts: {tracker.reacquisition_attempt_frames}")
    print(f"CSV: {args.csv}")
    if writer is not None:
        print(f"Video: {args.output}")
    if args.reference:
        report_reference(rows, args.reference)


if __name__ == "__main__":
    main()
