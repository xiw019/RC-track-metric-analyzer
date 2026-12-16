"""Tracker engines behind one interface: make(session) -> object with update(image, t).

"auto" reproduces Studio's choice and default options in run_job. The others force one engine,
so the same session can be compared across algorithms.
"""
from __future__ import annotations

from typing import Callable

from src.core.hybrid_tracker import HybridSingleObjectTracker
from src.core.joint_tracker import JointTracker
from src.core.motion_lock import MotionLock
from src.core.traffic import TrafficTracker

from .session import Session


class _Single:
    """Wrap a one-car tracker so every engine returns a list of samples."""
    def __init__(self, tracker):
        self.tracker = tracker
        self.initial_samples = [tracker.initial_sample]

    def update(self, image, t, **kwargs):
        return [self.tracker.update(image, t, **kwargs)]


def _traffic(s: Session, learn=False):
    return TrafficTracker.try_create(s.first, s.boxes, s.background, s.fps, None, learn, frame_count=s.frames)


def _joint(s: Session):
    return JointTracker(s.first, s.boxes, s.background, s.fps) if len(s.boxes) > 1 else None


def _motion(s: Session):
    tracker = MotionLock.try_create(s.first, s.boxes[0], s.background, s.fps) if len(s.boxes) == 1 else None
    return _Single(tracker) if tracker else None


def _hybrid(s: Session):
    return _Single(HybridSingleObjectTracker(s.first, s.boxes[0], s.background)) if len(s.boxes) == 1 else None


def _auto(s: Session):
    # Studio turns appearance learning on by default for multi-car runs.
    return _traffic(s, True) or _joint(s) or _motion(s) or _hybrid(s)


ENGINES: dict[str, Callable[[Session], object]] = {
    "auto": _auto, "traffic": _traffic, "traffic-learn": lambda s: _traffic(s, True),
    "joint": _joint, "motion-lock": _motion, "hybrid": _hybrid,
}


def register(name: str):
    """Add an experimental engine: @register('mine') def make(session): ..."""
    def wrap(make):
        ENGINES[name] = make
        return make
    return wrap


def engine_name(tracker) -> str:
    inner = getattr(tracker, "tracker", tracker)
    return {TrafficTracker: "traffic", JointTracker: "joint", MotionLock: "motion-lock",
            HybridSingleObjectTracker: "hybrid"}.get(type(inner), type(inner).__name__)


def make(name: str, session: Session):
    tracker = ENGINES[name](session)
    if tracker is None:
        raise ValueError(f"Engine {name} does not accept this selection.")
    return tracker
