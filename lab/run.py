"""Run one engine over a session and record samples and per-frame timing.

    python -m lab.run VIDEO --start 6000 --frames 1200 --cars 4 --engine auto --out runs/cup
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading
import time

import numpy as np

from src.core.frame_reader import tracking_frames

from . import dark, engines, hybrid, mixed, solo, start  # noqa: F401  (registers hybrid engines)
try:
    from . import guard  # noqa: F401  (needs scipy and scikit-learn)
except ImportError:
    pass
from .session import Session, open_session


def track(session: Session, engine: str = "auto") -> dict:
    tracker = engines.make(engine, session)
    prepare = getattr(getattr(tracker, "foreground", None), "prepare", None)
    cars = [[dict(frame=session.start, x=s.point[0], y=s.point[1], bbox=list(s.bbox), state=s.state, observed=True)]
            for s in tracker.initial_samples]
    timing = []
    if session.stabilizer is not None:
        prepare = None  # foreground must be computed on the stabilized frame
    with tracking_frames(session.video, session.start + 1, session.end, threading.Event(),
                         prefetch=prepare is not None, prepare=prepare) as frames:
        for index, image, *prepared in frames:
            kwargs = {"prepared": prepared[0]} if prepared else {}
            t0 = time.perf_counter()
            back = None
            if session.stabilizer is not None:
                image, back = session.stabilizer.warp(image)
                kwargs = {}
            rows = tracker.update(image, index - session.start, **kwargs)
            timing.append((time.perf_counter() - t0) * 1000)
            for car, row in zip(cars, rows):
                point, bbox = row.point, row.bbox
                if back is not None:
                    point, bbox = session.stabilizer.to_frame(back, point, bbox)
                car.append(dict(frame=index, x=float(point[0]), y=float(point[1]),
                                bbox=[float(v) for v in bbox], state=row.state, observed=bool(row.observed)))
    ms = np.array(timing)
    return dict(video=str(session.video), start=session.start, end=session.end, fps=session.fps,
                engine=engine if engine != "auto" else engines.engine_name(tracker), requested=engine,
                rf_calls=getattr(getattr(tracker, "rf", None), "calls", 0), boxes=session.boxes,
                timing=dict(median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                            max_ms=float(ms.max())),
                cars=[dict(id=i, samples=s) for i, s in enumerate(cars)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--frames", type=int, default=1200)
    p.add_argument("--cars", type=int, help="Use the first N Find cars proposals")
    p.add_argument("--boxes", type=Path, help="JSON list of [x, y, w, h] selections")
    p.add_argument("--calibration", type=Path, help="Studio calibration.json")
    p.add_argument("--engine", default="auto", choices=sorted(engines.ENGINES))
    p.add_argument("--stabilize", action="store_true", help="Warp every frame onto the start frame first")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    boxes = json.loads(a.boxes.read_text()) if a.boxes else None
    session = open_session(a.video, a.start, a.frames, boxes, a.cars, a.calibration, a.stabilize)
    result = track(session, a.engine)
    result["stabilized"] = a.stabilize
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "tracks.json").write_text(json.dumps(result))
    t = result["timing"]
    print(f"{result['engine']}: {len(session.boxes)} cars, {session.frames} frames, "
          f"{t['median_ms']:.1f} ms median, {t['p95_ms']:.1f} ms p95 -> {a.out / 'tracks.json'}")


if __name__ == "__main__":
    main()
