"""Core modules for tracking, homography, and trajectory processing."""

from .homography import HomographyTransform
from .trajectory import TrajectoryProcessor

__all__ = ["Tracker", "HomographyTransform", "TrajectoryProcessor"]


def __getattr__(name):
    # The legacy SAM2 tracker and its optional GPU dependencies are not
    # needed to start Studio, calibrate a clip, or track with OpenCV.
    if name == "Tracker":
        from .tracker import Tracker
        return Tracker
    raise AttributeError(name)
