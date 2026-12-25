"""Test change selection in a private Git repository and exercise the task runner."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import dev
from qa_plan import FULL, GROUPS, QUICK, RELEASE, changed_files, incremental


class GitScopeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Preserve empty Git config values after environment patches in other Windows tests.
        self.enterContext(patch.object(os, "environ", os.environ.copy()))
        for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
            os.environ.pop(key, None)
        self.git("init", "-q", "-b", "initial")
        self.git("config", "user.name", "QA")
        self.git("config", "user.email", "qa@example.invalid")
        self.git("config", "commit.gpgsign", "false")
        self.write(".gitignore", "local_data/\n")
        self.write("old file.py")
        self.write("keep.py")
        self.git("add", ".")
        self.git("commit", "-qm", "Baseline")
        self.git("branch", "baseline")

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, check=True, env=os.environ)

    def write(self, name, content="original\n"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf8")

    def test_index_worktree_rename_ignored_and_untracked_files(self):
        self.assertEqual(changed_files(self.root), set())
        self.git("mv", "old file.py", "renamed.py")
        self.write("keep.py", "staged\n")
        self.git("add", "keep.py")
        self.write("keep.py")
        self.write("local_data/private.mov")
        self.write("docs/新 说明.md")
        self.assertEqual(changed_files(self.root),
                         {"keep.py", "old file.py", "renamed.py", "docs/新 说明.md"})

    def test_base_includes_branch_work_without_unrelated_upstream_changes(self):
        self.git("checkout", "-qb", "feature")
        self.write("branch.py")
        self.git("add", ".")
        self.git("commit", "-qm", "Change branch")
        self.git("checkout", "-q", "baseline")
        self.write("upstream.py")
        self.git("add", ".")
        self.git("commit", "-qm", "Advance upstream")
        self.git("checkout", "-q", "feature")
        (self.root / "keep.py").unlink()
        self.assertEqual(changed_files(self.root), {"keep.py"})
        self.assertEqual(changed_files(self.root, "baseline"), {"keep.py", "branch.py"})

    def test_unresolved_conflict_blocks_selection(self):
        self.git("checkout", "-qb", "feature")
        self.write("keep.py", "ours\n")
        self.git("commit", "-qam", "Edit feature")
        self.git("checkout", "-q", "baseline")
        self.write("keep.py", "theirs\n")
        self.git("commit", "-qam", "Edit baseline")
        conflict = subprocess.run(["git", "merge", "feature"], cwd=self.root, capture_output=True, env=os.environ)
        self.assertNotEqual(conflict.returncode, 0)
        with self.assertRaisesRegex(SystemExit, "Resolve Git conflicts"):
            changed_files(self.root)

    def test_unknown_base_cannot_pass_as_clean(self):
        with self.assertRaisesRegex(SystemExit, "Cannot select tests"):
            changed_files(self.root, "missing")


class PlanTests(unittest.TestCase):
    def select(self, *paths):
        return incremental(set(paths), dev.ROOT)

    def test_quick_and_frontend_scope(self):
        self.assertEqual(self.select(), QUICK)
        self.assertEqual(self.select("README.MD"), QUICK)
        ui = self.select("frontend/src/Studio.tsx")
        self.assertTrue(ui.web and ui.build)
        self.assertEqual(ui.modules, ("api_contract",))
        self.assertFalse(ui.all_python or ui.browser)
        guide = self.select("apps/guide/steps.txt", "docs/Practice.md")
        self.assertIn("release", guide.modules)
        self.assertTrue(guide.web)

    def test_mixed_edits_union_and_deduplicate(self):
        plan = self.select("frontend/src/Workspace.tsx", "src/domain/activity.py",
                           "src/web/services/activity_workspace.py", "tests/test_mot.py")
        self.assertTrue(plan.web and plan.build)
        self.assertEqual(plan.modules, ("activity", "activity_api", "api_contract", "mot", "run_golden",
                                        "track_library"))
        self.assertFalse(plan.all_python)
        merged = self.select("src/web/services/tracking_jobs.py", "src/web/routes/recordings.py")
        self.assertEqual([s for s in merged.modules if s.startswith("studio_api")], ["studio_api"])

    def test_focused_rules_and_module_inventory(self):
        for path, name in [
            ("src/core/rf_recovery/search.py", "car_search"),
            ("src/core/tracker_factory.py", "tracker_adapters"),
            ("src/core/video_frames.py", "video_frames"),
            ("src/web/services/media.py", "video_frames"),
            ("src/core/rf_recovery/__init__.py", "video_frames"),
            ("src/core/tracking_samples.py", "tracker_adapters"),
            ("src/web/services/tracking_jobs.py", "frame_reader"),
            ("src/live/session.py", "live_track"),
            ("src/live/session.py", "timing_health"),
            ("src/web/services/practice_store.py", "live_review"),
            ("src/web/routes/activities.py", "live_review"),
            ("src/live/clips.py", "practice_video"),
            ("src/web/services/run_analysis.py", "practice_video"),
            ("src/live/track.py", "live_track"),
            ("src/live/continuous.py", "live_track"),
            ("src/core/grid_detection.py", "grid_detection"),
            ("src/web/services/tracking_jobs.py", "web_services"),
            ("src/web/services/practice_store.py", "practice_storage"),
            ("src/web/services/vehicle_shells.py", "practice_storage"),
            ("src/web/services/vehicle_shells.py", "vehicle_shells"),
            ("src/web/services/practice_identity.py", "vehicle_shells"),
            ("src/web/services/reid_feedback.py", "vehicle_shells"),
            ("src/web/services/practice_identity.py", "vehicle_photos"),
            ("src/web/services/reid_feedback.py", "vehicle_photos"),
            ("src/web/services/practice_writer.py", "photo_sources"),
            ("src/web/services/practice_writer.py", "photo_archive"),
            ("src/web/services/practice_archive.py", "photo_archive"),
            ("src/live/session.py", "photo_archive"),
            ("src/web/services/reid_feedback.py", "photo_sources"),
            ("src/live/continuous.py", "photo_sources"),
            ("src/core/reid.py", "photo_sources"),
            ("src/domain/livery.py", "practice"),
            ("src/domain/registration.py", "registration"),
            ("src/web/services/registrations.py", "activity_api"),
            ("src/web/services/overhead.py", "studio_api"),
            ("tests/practice_benchmark.py", "practice_storage"),
            ("tests/practice_pressure.py", "practice_pressure"),
            ("tests/pressure_trace.py", "pressure_trace"),
            ("src/live/receiver.py", "practice_pressure"),
            ("src/web/services/practice_writer.py", "pressure_trace"),
            ("src/analysis/metrics.py", "chrono"),
            ("src/analysis/metrics.py", "live_track"),
            ("src/web/measurements.py", "session_laps"),
            ("src/web/measurements.py", "drivable"),
            ("src/web/measurements.py", "track_alignment"),
            ("src/web/measurements.py", "track_limits"),
            ("src/web/services/catalogue_schema.py", "report_reopen"),
            ("src/web/services/job_receipts.py", "job_restart"),
            ("src/web/services/report_projection.py", "report_reopen"),
            ("src/web/routes/results.py", "report_reopen"),
            ("apps/windows/Upgrade.cs", "windows_upgrade"),
            ("export_session.py", "export_session"),
            ("src/web/routes/exports.py", "api_contract"),
            ("src/web/services/result_service.py", "run_golden"),
            ("src/live/practice.py", "run_golden"),
            ("src/analysis/timing.py", "run_golden"),
            ("src/analysis/timing.py", "practice"),
            ("src/analysis/timing.py", "session_laps"),
            ("tests/api_contract.txt", "api_contract"),
            ("tests/golden_oval.json", "run_golden"),
        ]:
            self.assertIn(name, self.select(path).modules)
        for group in GROUPS.values():
            for name in group.split():
                self.assertTrue((dev.ROOT / "tests" / f"test_{name}.py").is_file(), name)

    def test_broad_changes_and_missing_tests_expand_scope(self):
        for path in ("src/web/api.py", "src/web/schemas.py", "requirements.txt",
                     "dev.py", "qa_plan.py", "src/new.py", "tests/test_deleted.py"):
            self.assertEqual(self.select(path), FULL, path)
        self.assertEqual(self.select("dev.py", "tests/browser_fixture.py"), RELEASE)
        self.assertEqual(self.select("frontend/package-lock.json"), RELEASE)
        for path in ("frontend/tests/runDesk.mjs", "tests/activity_browser_fixture.py", "tests/dashboard_browser_fixture.py"):
            plan = self.select(path)
            self.assertTrue(plan.build and plan.web and plan.browser)
        self.assertEqual(self.select("tests/browser_fixture.py").modules, ("run_golden",))

    def test_release_builds_once_and_runs_all_exercises(self):
        with patch.object(dev, "dependencies"), patch.object(dev, "run") as run, \
                patch.object(dev, "interpreter", return_value="python"), \
                patch.object(subprocess, "run") as runner:
            dev.verify(RELEASE)
        calls = [call.args for call in run.call_args_list]
        self.assertEqual(sum("build" in args for args in calls), 1)
        self.assertTrue(any("discover" in args for args in calls))
        self.assertTrue(any("test" in args for args in calls))
        self.assertEqual([call.args[0][-1] for call in runner.call_args_list],
                         ["tests/browser_fixture.py", "tests/activity_browser_fixture.py", "tests/dashboard_browser_fixture.py"])

    def test_failed_build_never_exercises_stale_assets(self):
        with patch.object(dev, "engine"), patch.object(dev, "browser_tests") as browser, \
                patch.object(dev, "web", side_effect=subprocess.CalledProcessError(1, "build")):
            with self.assertRaises(subprocess.CalledProcessError):
                dev.verify(RELEASE)
        browser.assert_not_called()

    def test_plan_only_does_not_run_tests(self):
        with patch.object(os, "environ", os.environ.copy()), patch("builtins.print"), \
                patch("sys.argv", ["dev.py", "changed", "--plan"]), \
                patch.object(dev, "changed_files", return_value={"src/domain/activity.py"}), \
                patch.object(dev, "verify") as verify:
            dev.main()
        verify.assert_not_called()
