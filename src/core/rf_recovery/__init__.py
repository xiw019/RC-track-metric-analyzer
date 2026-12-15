"""Propose RF-DETR candidates for short gaps, keeping original measurements intact."""
from collections import defaultdict
from pathlib import Path
from threading import Event
from typing import Callable

import cv2

from .detector import available, load_detector
from .gating import forecast
from ..video_time import frame_count, seek

__all__ = ["available", "recover"]


def _schedule(cars, start_at=0, smooth=False):
    """A candidate never updates the measured history or extends the search horizon."""
    gaps = defaultdict(list)
    for car in cars:
        history = []
        for row in car["samples"]:
            if row.get("state") in ("initialized", "corrected"):
                history = []
            i = row["frame"]
            if row["observed"]:
                history.append((i, row["x"], row["y"]))
                history = history[-5:]
            elif i >= start_at and history and 1 <= i - history[-1][0] <= 10:
                if smooth:
                    from .verify import kalman_forecast
                    prior = kalman_forecast(history, i)
                else:
                    prior = forecast(history, i)
                gaps[i].append((row, prior))
    return gaps


def _overlap(a, b):
    """Two cars should not be assigned the same detection."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    h = max(0, min(ay + ah, by + bh) - max(ay, by))
    return w * h > 0.5 * min(aw * ah, bw * bh)


def recover(video_path: Path, result: dict, cancel: Event,
            progress: Callable[[float, str], None], *, device="auto", allowed=None,
            confirm=False, start_at=0) -> dict:
    """Attach only passed candidates. Cancellation or failure leaves the input untouched."""
    if cancel.is_set():
        return result
    cars = result["cars"]
    gaps = _schedule(cars, start_at, smooth=confirm)
    # A recent turn can invalidate either motion model. Check the median
    # velocity crop as a second opinion only if the Kalman crop misses.
    alternate = {id(row): prior for batch in _schedule(cars, start_at).values()
                 for row, prior in batch} if confirm else {}
    total = sum(map(len, gaps.values()))
    accepted = []
    if gaps:
        start = max(start_at, min(car["samples"][0]["frame"] for car in cars if car["samples"]))
        measured = defaultdict(list)
        for car in cars:
            for row in car["samples"]:
                if row["frame"] in gaps and row["observed"] and row.get("bbox"):
                    measured[row["frame"]].append(row["bbox"])
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise ValueError("Cannot open the recording for RF-DETR.")
            for key, prop in (("width", cv2.CAP_PROP_FRAME_WIDTH),
                              ("height", cv2.CAP_PROP_FRAME_HEIGHT),
                              ("frames", cv2.CAP_PROP_FRAME_COUNT)):
                actual = frame_count(cap, video_path) if key == "frames" else round(cap.get(prop))
                expected = result["video"].get(key)
                if actual and expected and actual != expected:
                    raise ValueError(f"Recording and tracking {key} do not match.")
            progress(0, "Loading RF-DETR Small for gap recovery")
            if cancel.is_set():
                return result
            predict = load_detector(device)
            backgrounds = []
            attempted = 0
            # Decode once for all cars. Retrieve only background and gap frames.
            if start and not seek(cap, video_path, start):
                raise ValueError("Cannot seek to the start of the RF-DETR scan.")
            for i in range(start, max(gaps) + 1):
                if cancel.is_set():
                    return result
                if not cap.grab():
                    raise ValueError(f"Cannot decode frame {i} for RF-DETR.")
                background = 0 <= i - start < 120 and (i - start) % 15 == 0
                if not background and i not in gaps:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot read frame {i} for RF-DETR.")
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if background:
                    backgrounds.append(gray)
                candidates = []
                for row, prior in gaps.get(i, ()):
                    if cancel.is_set():
                        return result
                    hit = predict(frame, prior, gray, backgrounds)
                    fallback = alternate.get(id(row))
                    if (not hit and fallback is not None and
                            (prior[0]-fallback[0])**2 + (prior[1]-fallback[1])**2 > 4):
                        hit = predict(frame, fallback, gray, backgrounds)
                    attempted += 1
                    progress(attempted / total, f"RF-DETR · {attempted} / {total}")
                    if hit and allowed is not None and not allowed((hit["x"], hit["y"]), i):
                        continue
                    if hit and not any(_overlap(hit["bbox"], box) for box in measured[i]):
                        candidates.append((row, hit))
                # If two missing cars point to one object, retain neither identity.
                for row, hit in candidates:
                    if not any(row is not other and _overlap(hit["bbox"], alt["bbox"])
                               for other, alt in candidates):
                        accepted.append((row, hit))
        finally:
            cap.release()

    if cancel.is_set():
        return result
    for car in cars:
        for row in car["samples"]:
            if row["frame"] >= start_at and row.get("state") not in ("rf-confirmed", "bidirectional"):
                row.pop("recovery", None)
    for row, hit in accepted:
        row["recovery"] = hit
    result["recovery"] = dict(model="RF-DETR Small", attempted=total, accepted=len(accepted))
    if confirm:
        from .verify import promote
        result["recovery"].update(device=device if total else None, confirmed=promote(cars, start_at))
    progress(1, f"RF-DETR · {len(accepted)} / {total} candidates accepted")
    return result
