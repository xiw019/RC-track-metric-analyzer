"""One tracking problem: a video range, its background and the selected cars.

This mirrors the setup in src/web/api.py run_job, without the web server,
the library or the job queue, so tracking algorithms can be compared offline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import cv2
import numpy as np

from src.core.frame_reader import median_background, read_frames
from src.core.rf_recovery.search import reference_frames

Box = tuple[float, float, float, float]


@dataclass
class Session:
    video: Path
    start: int
    end: int
    fps: float
    width: int
    height: int
    boxes: list[Box]
    background: np.ndarray = field(repr=False)
    first: np.ndarray = field(repr=False)
    # Image -> floor metres, when the recording is calibrated.
    homography: np.ndarray | None = field(default=None, repr=False)
    # Maps each frame onto the start frame (camera motion compensation), or None.
    stabilizer: object | None = field(default=None, repr=False)

    @property
    def frames(self) -> int:
        return self.end - self.start + 1

    def to_metres(self, points: np.ndarray) -> np.ndarray | None:
        if self.homography is None:
            return None
        p = np.asarray(points, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.homography).reshape(-1, 2)


def read_frame(video: Path, index: int) -> np.ndarray:
    return read_frames(video, [index])[0]


def metadata(video: Path) -> dict:
    cap = cv2.VideoCapture(str(video))
    try:
        return dict(fps=cap.get(cv2.CAP_PROP_FPS), frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


def calibration_homography(path: Path) -> np.ndarray | None:
    """Studio calibration.json: four image corners of a width x height metre rectangle."""
    data = json.loads(Path(path).read_text())
    w, h = float(data["width"]), float(data["height"])
    src = np.float32(data["points"][:4])
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.getPerspectiveTransform(src, dst)


def find_cars(video: Path, frame: int, start: int, end: int, fps: float) -> list[dict]:
    """The same proposals Studio offers in Find cars, best first."""
    from src.core.refinement import find_cars as studio_find_cars
    image = read_frame(video, frame)
    refs = [cv2.cvtColor(read_frame(video, i), cv2.COLOR_BGR2GRAY)
            for i in reference_frames(frame, start, end, fps)]
    # A selection off the track makes TrafficTracker refuse the whole group.
    from .trackmask import predicate, track_mask
    sample = read_frames(video, np.linspace(start, end, min(9, end - start + 1), dtype=int))
    allowed = predicate(track_mask(median_background(sample)))
    return [c for c in studio_find_cars(image, refs, "cpu")["candidates"]
            if allowed((c["bbox"][0] + c["bbox"][2] / 2, c["bbox"][1] + c["bbox"][3] / 2))]


def open_session(video, start, frames, boxes=None, max_cars=None, calibration=None, stabilize=False) -> Session:
    video = Path(video)
    meta = metadata(video)
    end = min(meta["frames"] - 1, start + frames - 1)
    if boxes is None:
        found = find_cars(video, start, start, end, meta["fps"])
        boxes = [tuple(c["bbox"]) for c in found[:max_cars]]
        if not boxes:
            raise ValueError("Find cars returned nothing at the start frame.")
    # As in run_job: nine samples of the range, the first one is the seed frame.
    images = read_frames(video, np.linspace(start, end, min(9, end - start + 1), dtype=int))
    stabilizer = None
    if stabilize:
        from .stabilize import Stabilizer
        stabilizer = Stabilizer(images[0])
        images = [images[0]] + [stabilizer.warp(i)[0] for i in images[1:]]
    background = median_background(images)
    return Session(video, start, end, meta["fps"], meta["width"], meta["height"],
                   [tuple(map(float, b)) for b in boxes], background, images[0],
                   calibration_homography(calibration) if calibration else None, stabilizer)
