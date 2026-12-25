"""Choose local checks without loading Studio, NumPy or OpenCV."""
from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
import os
from pathlib import Path
import subprocess


BROWSER_FIXTURES = ("tests/browser_fixture.py", "tests/activity_browser_fixture.py",
                    "tests/dashboard_browser_fixture.py")


def changed_files(root: Path, base: str | None = None) -> set[str]:
    """Include both sides of renames and changes hidden by later worktree edits."""
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.PIPE,
                                           env=os.environ.copy())
        except subprocess.CalledProcessError as exc:
            detail = os.fsdecode(exc.stderr).strip()
            raise SystemExit(f"Cannot select tests. Git {args[0]} failed. {detail}") from None

    if git("ls-files", "--unmerged", "-z"):
        raise SystemExit("Resolve Git conflicts before selecting tests.")
    start = "HEAD"
    if base:
        ref = git("rev-parse", "--verify", "--end-of-options", base + "^{commit}").strip()
        start = git("merge-base", "HEAD", ref.decode("ascii")).decode("ascii").strip()
    diff = ("diff", "--name-only", "--no-renames", "-z")
    paths = [
        git(*diff, "--cached", start, "--"),
        git(*diff, "--"),
        git("ls-files", "--others", "--exclude-standard", "-z"),
    ]
    return {os.fsdecode(item) for data in paths for item in data.split(b"\0") if item}


@dataclass(frozen=True)
class Plan:
    modules: tuple[str, ...] = ()
    all_python: bool = False
    web: bool = False
    build: bool = False
    browser: bool = False

    def describe(self) -> str:
        steps = []
        if self.all_python:
            steps.append("all Python tests")
        elif self.modules:
            steps.append("Python " + ", ".join(self.modules))
        if self.web:
            steps.append("frontend tests")
        if self.build:
            steps.append("TypeScript and production build")
        if self.browser:
            steps.append("all Chrome exercises")
        return " | ".join(steps)


QUICK = Plan(("activity", "analysis_contract", "web_services", "release",
              "activity_api.ActivityApiTests.test_studio_requires_run_sources_and_has_no_archive_routes"),
             web=True)
FULL = Plan(all_python=True, web=True, build=True)
RELEASE = Plan(all_python=True, web=True, build=True, browser=True)


GROUPS = {
    "tracking": "acceleration appearance bidirectional car_search hybrid_tracker joint_tracker mot "
                "motion_lock ort_detector reacquire rf_recovery tracker_adapters tracking_engine traffic",
    "grid": "drivable grid_detection lens_calibration seam_detection tile_fit track_alignment track_limits",
    "metrics": "bird chrono frame_reader g_meter session_laps",
    "api": "studio_api activity activity_api track_library registration analysis_contract "
           "web_services export_session api_contract run_golden",
    "windows": "ai_install payload release windows_upgrade",
}

# Behaviour-level checks that must survive storage and API rewrites.
SAFETY_NET = (("src/web/", "src/live/", "src/domain/", "src/analysis/"), ("api_contract", "run_golden"))

# Patterns match repository paths, including nested directories. Union every matching rule.
ACTIVITY = "activity activity_api track_library"
RESULTS = GROUPS["metrics"] + " analysis_contract export_session"
RULES = (
    ("src/core/tracker_factory.py src/core/tracking_samples.py src/core/foreground.py",
     "live frame_reader web_services studio_api " + GROUPS["tracking"]),
    ("src/web/services/tracking_jobs.py", "frame_reader"),
    ("src/live/session.py src/live/continuous.py src/live/track.py", "live_track"),
    ("src/core/encoding.py", "live windows_camera studio_api"),
    ("src/analysis/timing.py src/domain/practice.py",
     "session_laps review_boundaries practice live"),
    ("src/web/services/assignments.py src/web/services/vehicle_*.py src/web/routes/vehicles.py",
     "assignments recording_assignments"),
    ("src/web/services/vehicle_library.py src/web/services/vehicle_shells.py src/web/services/reid_feedback.py "
     "src/web/services/assignments.py src/web/services/vehicle_directory.py src/web/routes/vehicles.py "
     "src/web/services/practice_*.py src/web/routes/live.py",
     "review_boundaries vehicle_library vehicle_shells vehicle_photos photo_sources"),
    ("src/web/services/vehicle_shells.py", "practice practice_storage"),
    ("src/web/services/tracking_jobs.py src/web/services/result_service.py", "review_boundaries vehicle_library"),
    ("src/core/reid.py", "vehicle_library vehicle_shells live photo_sources"),
    ("src/live/continuous.py", "photo_sources"),
    ("src/live/session.py src/live/continuous.py src/live/practice.py src/web/services/practice_store.py "
     "src/web/services/practice_writer.py", "timing_health"),
    ("src/live/clips.py src/web/routes/live.py src/web/services/practice_*.py "
     "src/web/services/recording_store.py src/web/services/run_analysis.py src/core/video_frames.py",
     "practice_video"),
    ("src/web/services/run_analysis.py src/analysis/metrics.py", "practice live_track review_boundaries"),
    ("src/live/session.py src/live/continuous.py src/web/routes/live.py src/web/routes/activities.py "
     "src/web/services/practice_*.py src/web/services/activity_catalogue.py src/web/services/vehicle_library.py",
     "live_review"),
    ("src/live/session.py src/web/routes/live.py src/web/services/practice_*.py "
     "src/web/services/activity_catalogue.py src/web/services/vehicle_library.py", "photo_archive"),
    ("src/domain/layout_match.py src/core/track_features.py src/web/services/track_recognition.py "
     "src/web/services/track_observation.py experiments/track_benchmark.py",
     "track_recognition activity_api windows_camera track_library"),
    ("src/domain/registration.py src/web/services/registrations.py src/web/services/overhead.py "
     "src/web/routes/track_library.py src/web/services/track_library.py", "registration activity_api track_library track_recognition"),
    ("src/web/services/overhead.py", "studio_api bird drivable"),
    ("src/web/services/calibration_edits.py src/web/routes/calibration.py src/web/routes/recordings.py "
     "src/web/services/recording_store.py", "run_source_ownership session_laps studio_api track_limits"),
    ("src/domain/activity.py src/domain/track_library.py src/web/routes/activities.py "
     "src/web/services/activity_catalogue.py src/web/services/activity_workspace.py "
     "src/web/routes/track_library.py src/web/services/track_library.py", ACTIVITY),
    ("src/analysis/*.py src/web/measurements.py src/web/services/result_service.py "
     "src/web/routes/exports.py src/web/routes/results.py src/core/bird.py "
     "src/web/services/report_projection.py",
     RESULTS + " offline_report report_reopen"),
    ("src/web/services/recording_store.py src/web/routes/calibration.py src/web/routes/recordings.py",
     "report_reopen"),
    ("src/web/services/catalogue_schema.py src/web/services/recording_store.py "
     "src/web/services/result_service.py src/web/services/run_results.py "
     "src/web/services/job_receipts.py src/web/services/tracking_jobs.py",
     "report_reopen job_restart run_reorganization run_source_ownership recording_assignments assignments "
     "standings_scale offline_report web_services"),
    ("src/web/services/recording_store.py src/web/services/activity_catalogue.py "
     "src/web/routes/calibration.py src/core/track_alignment.py", "offline_report"),
    ("src/web/routes/tracking.py src/web/services/tracking_jobs.py",
     "studio_api.StudioTests.test_job_visibility_and_cancellation_before_publication "
     "studio_api.StudioTests.test_worker_failure_reaches_the_owner"),
    ("src/core/bird.py src/web/measurements.py", "bird drivable track_alignment track_limits session_laps"),
    ("src/core/frame_reader.py src/web/services/media.py", "frame_reader bird web_services activity_api"),
    ("src/core/video_frames.py src/web/services/media.py src/web/preview.py src/web/routes/recordings.py "
     "src/web/services/tracking_samples.py src/web/routes/tracking.py src/core/bidirectional.py "
     "src/core/rf_recovery/__init__.py", "video_frames"),
    ("src/core/video_frames.py", "frame_reader activity_api studio_api bidirectional rf_recovery live windows_camera"),
    ("src/core/grid_detection.py src/core/seam_detection.py src/web/routes/calibration.py", GROUPS["grid"]),
    ("src/core/drivable.py src/core/track_limits.py src/core/tile_fit.py src/core/track_alignment.py "
     "src/core/lens_calibration.py", "drivable track_limits tile_fit track_alignment lens_calibration bird"),
    ("experiments/mot.py experiments/fixed_camera_mot.py", "mot"),
    ("src/core/acceleration.py src/core/appearance.py src/core/bidirectional.py "
     "src/core/hybrid_tracker.py src/core/joint_tracker.py "
     "src/core/mot.py src/core/motion_lock.py src/core/refinement.py src/core/reid.py "
     "src/core/rf_recovery/*.py src/core/traffic.py", GROUPS["tracking"]),
    ("src/web/services/tracking_jobs.py src/web/services/tracking_samples.py "
     "src/web/routes/tracking.py",
     "web_services activity_api " + GROUPS["tracking"]),
    ("src/web/services/recording_store.py src/web/routes/recordings.py "
     "src/web/camera.py src/web/preview.py src/web/routes/calibration.py", GROUPS["api"]),
    ("src/live/*.py src/web/routes/live.py src/web/services/practice_*.py src/domain/practice.py src/domain/livery.py",
     "live windows_camera practice"),
    ("src/web/services/practice_*.py src/web/routes/live.py tests/practice_benchmark.py", "practice_storage"),
    ("tests/practice_pressure.py tests/pressure_trace.py src/web/services/practice_writer.py "
     "src/web/services/practice_store.py src/live/receiver.py src/live/continuous.py", "pressure_trace practice_pressure"),
    ("tests/run_fixture.py", "studio_api session_laps video_frames analysis_contract track_library "
     "review_boundaries web_services"),
    ("export_session.py", "export_session analysis_contract"),
    ("tests/api_contract.txt", "api_contract"),
    ("tests/golden_oval.json", "run_golden"),
    ("apps/windows/* apps/macos/* apps/common.py apps/set_version.py VERSION tests/*.cs", GROUPS["windows"]),
)


def incremental(paths: set[str], root: Path) -> Plan:
    modules = set()
    web = build = browser = full = False
    for path in paths:
        if path == "tests/practice_clips.py":
            modules.update(("practice_video", "live_review"))
            web = build = browser = True
        elif path in BROWSER_FIXTURES or (
            path.startswith("frontend/tests/") and not path.endswith(".test.mjs")
        ):
            web = build = browser = True
            if path in BROWSER_FIXTURES:
                # The golden results reuse these seeds.
                modules.add("run_golden")
        elif path in ("frontend/package.json", "frontend/package-lock.json"):
            full = browser = True
        elif path.startswith("frontend/"):
            web = build = True
            if path.startswith("frontend/src/"):
                # Client paths must exist in the HTTP contract.
                modules.add("api_contract")
        elif path == "docs/Practice.md" or path.startswith("apps/guide/"):
            web = True
            modules.add("release")
        elif path.lower().endswith(".md") and (path.startswith("docs/") or "/" not in path):
            continue
        elif path.startswith("tests/test_") and path.endswith(".py"):
            name = Path(path).stem
            if name.isidentifier() and path == f"tests/{name}.py" and (root / path).is_file():
                modules.add(name.removeprefix("test_"))
            else:
                full = True
        else:
            if path.startswith(SAFETY_NET[0]):
                modules.update(SAFETY_NET[1])
            matches = [tests for patterns, tests in RULES
                       if any(fnmatchcase(path, pattern) for pattern in patterns.split())]
            if not matches:
                full = True
            for tests in matches:
                modules.update(tests.split())
    if full:
        return RELEASE if browser else FULL
    if not web and not modules:
        return QUICK
    selected = sorted(name for name in modules if "." not in name or name.split(".")[0] not in modules)
    return Plan(tuple(selected), web=web, build=build, browser=browser)
