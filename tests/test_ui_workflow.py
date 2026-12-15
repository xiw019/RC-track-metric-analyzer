"""Readiness and event integration checks without loading tracking models."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.ui.app import AppUI, create_app
from src.core.tracker import TrackedObject


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paths = [str(self.root / "cache" / name) for name in ("frames", "output", "exports")]
        self.ui = AppUI(*self.paths)
        self.session = self.ui._get_session("test")

    def test_tracking_requires_ready_video_and_positive_selection(self):
        self.assertFalse(self.ui._can_track("test")["interactive"])
        self.session.video_ready = True
        car = TrackedObject(1)
        self.session.objects[1] = car
        car.add_point(10, 10, positive=False)
        self.assertFalse(self.ui._can_track("test")["interactive"])
        car.add_point(12, 12, positive=True)
        self.assertTrue(self.ui._can_track("test")["interactive"])
        car.remove_last()
        self.assertFalse(self.ui._can_track("test")["interactive"])

    def test_export_waits_for_trajectory_and_invalidates_for_new_video(self):
        self.session.video_ready = True
        self.session.tracker = SimpleNamespace(trajectories={})
        self.assertFalse(self.ui._has_tracks("test")["interactive"])
        self.session.tracker.trajectories = {1: [(0, 10, 10)]}
        self.assertTrue(self.ui._has_tracks("test")["interactive"])
        self.session.video_ready = False
        self.assertFalse(self.ui._has_tracks("test")["interactive"])

    def test_ui_builds_and_report_chain_detects_laps_before_plotting(self):
        # Build inside one running loop so Gradio can share it for all queue locks.
        async def build():
            return create_app(*self.paths)

        with patch("src.ui.app.UserManager"):
            app = asyncio.run(build())
        cfg = app.get_config_file()
        tabs = [c["props"].get("id") for c in cfg["components"] if c["type"] == "tabitem"]
        self.assertTrue({"workspace", "calibration", "analysis"}.issubset(set(tabs)))
        report = next(c["id"] for c in cfg["components"] if c["props"].get("value") == "Build session report")
        event = next(d for d in cfg["dependencies"] if [report, "click"] in [list(t) for t in d["targets"]])
        self.assertEqual(app.fns[event["id"]].fn.__name__, "on_detect_laps")
        follow = next(d for d in cfg["dependencies"] if d.get("trigger_after") == event["id"])
        self.assertEqual(app.fns[follow["id"]].fn.__name__, "on_plot")


if __name__ == "__main__":
    unittest.main()
