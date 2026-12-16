# RC Track Studio engineering handoff

**Baseline reviewed on 16 December 2026** · Windows v0.4.6 · source commit `ef219b3` · PR #6

**Branch review on 16 December 2026.** P0.1 is implemented locally on `refactor/p0.1-tracking-jobs` against `d2d9063`. It has not been merged or released. The remaining roadmap items are proposals. See the [queue validation notes](docs/TrackingQueue.md) for evidence, known limitations and rollback.

**Reliability follow up.** The local branches `refactor/job-history` and `refactor/track-publication` build on P0.1 in that order. Delayed polls can read recent terminal snapshots. An interrupted track replacement can recover the prior backup at startup. See the same validation notes before switching to older code.

## Start here in a new workspace

Start with a design review unless the current request specifies a different task. The previous modularization has shipped. P0.1 awaits review on this branch.

For a short first review, compare **P0.1** with `d2d9063`. Follow the calls from [the three job endpoints](src/web/routes/tracking.py) to [TrackingJobs](src/web/services/tracking_jobs.py), then inspect [the service tests](tests/test_web_services.py). Defer changes to the tracker and archive format.

> Read this handoff, [the previous regression report](docs/Refactoring.md) and the current code. Check the branch, local edits and changes since `ef219b3`. Trace one tracking request and one saved session through the application. Recommend the smallest first change, list its affected files, explain what could break, and propose tests and a rollback. Present the plan before editing code.

Run these commands at the repository root. They only inspect the checkout.

```powershell
git status
git log ef219b3..HEAD
git log v0.4.6..HEAD
git show HEAD:VERSION
```

If the history has advanced, use current code to resolve differences. Preserve work already in the checkout. Read [Development](docs/Development.md) for environment setup, [frontend notes](frontend/README.md) for module ownership and [Releasing](RELEASING.md) before any release work.

## Product direction and scope

Drivers want to compare laps, understand where they gain or lose time, and return to a saved session without running detection again. Computer vision supplies observations. A recording with no calibration or only a partial lap must still be useful.

Keep two workflows distinct.

1. **Prepare data.** Import a fixed camera video, choose the analysis interval, detect the RCP tile grid, adjust points or mark them manually, review the projection and finish line, select and name cars, then track.
2. **Use data.** Open the report, review Track Metric, compare laps, inspect Telemetry and export results. Opening a recording or archive for analysis must not start detection or tracking.

For the proposed refactor, preserve visible behavior, English and Simplified Chinese labels, data formats, API responses, export precision, tracking decisions and calibration mathematics. Treat detection accuracy work, model training and new features as separate projects. Future inputs could include EZLap timing, live camera feeds and external telemetry. They motivate the data model, but there is no approved integration or mobile delivery in this plan.

## What shipped

PR #6 merged the work from `refactor/modularization` at `8f335db` into `main` at `ef219b3`. The comparison baseline before that work was `ce159ff`.

* The editor gained dedicated hooks for navigation, analysis range, car selection, detection, naming, calibration and the finish line. Playback timing, box rendering and tile geometry moved out of large UI components.
* The analysis frame now exposes a smaller control interface. Time alignment has a TypeScript module. The telemetry chart reuses a static layer while the cursor moves within a sector.
* The API now creates a recording store, a result service and a tracking queue per application instance. Five route modules handle recordings, calibration, tracking, results and exports. Saved sessions still have a separate registrar.
* Core tracking and calibration calculations did not change. The previous work included a Windows CPU run and a native WebView2 check. CUDA and macOS were not revalidated in that round.

The Windows installer was refreshed under the existing v0.4.6 tag by explicit request. See the release notes below before comparing builds.

## Trace the system before changing it

### From a selection to a result

1. [Studio](frontend/src/Studio.tsx) loads a recording. [Workspace](frontend/src/Workspace.tsx) coordinates the editor. [Navigation](frontend/src/flow/navigation.ts) keeps the current surface separate from the editing step. A new import or active job opens the editor. Existing recordings open in analysis.
2. [Car detection](frontend/src/analysis/useCarDetection.ts) can suggest candidates. Manual selection cancels the scan. [Car naming](frontend/src/analysis/useCarName.ts) distinguishes a saved car from a reused slot in a different selection.
3. [Request schemas](src/web/schemas.py) and [tracking routes](src/web/routes/tracking.py) validate frame bounds, boxes, car IDs and resume requests. Source frame bounds are inclusive. A range starting later in the video retains the source timebase.
4. [TrackingJobs](src/web/services/tracking_jobs.py) reads the background, prepares track limits, chooses an engine and runs the frame loop. [The decoder](src/core/frame_reader.py) supports cancellation and prepared frames. [Sample handling](src/web/services/tracking_samples.py) preserves identity, revisions, corrections and association diagnostics.
5. The worker reviews gaps, checks cancellation under the recording lock and publishes the result. A successful rerun preserves the previous track in `previous.json`. The UI [polls the job](frontend/src/analysis/useTrackingJob.ts) and opens analysis on completion.
6. [ResultService](src/web/services/result_service.py) loads raw tracks and calls [measurements](src/web/measurements.py). Projection uses its own lock. The [export routes](src/web/routes/exports.py) consume the same result service.

### Three meanings of session

* [The editor session](frontend/src/library/recording.ts) contains a video, optional result, job and draft. This is transient UI state.
* [Saved sessions](src/web/saved_sessions.py) store a version 1 ZIP containing `metadata.json`, `results.json` and an optional `bird.jpg`. The source video stays in the library. Opening a snapshot reads its stored results and checks source size and modification time for playback availability. Saving verifies the recording revision before and after creating the result.
* [The workbench session](frontend/src/analysis/workbench/session.ts) converts results into display data. Observed samples supply measured telemetry. Incomplete distance traces fall back to the timeline. Distance comparison requires complete profiles, at least two laps, a usable projection and a valid reference path of 201 points.

Preserve these different lifetimes. A new domain model should describe the race data that they share. Keep draft controls, browser objects and file handles with their existing owners.

## Proposed roadmap

The priority groups describe impact. Use each numbered item as a review boundary. P2 depends on the data model work. Start with tests around the current behavior. Avoid combining the queue, tracker and data model changes in one review.

### P0.1 · Encapsulate the job queue

**Implemented on this branch.** [Tracking routes](src/web/routes/tracking.py) now request public snapshots and detection through [TrackingJobs](src/web/services/tracking_jobs.py). [Car renaming](src/web/routes/results.py) and [snapshot saving](src/web/saved_sessions.py) use the same recording guard. The original review sequence follows for comparison with the baseline.

1. Characterize status lookup, cancellation and listing with two owners. Then move these three operations into `TrackingJobs`. Candidate methods are `status(owner, job_id)`, `cancel(owner, job_id)` and `active(owner)`. Return public snapshots without the owner, event or other private fields.
2. Move detection submission behind a queue method. Keep frame searches and tracking on the same worker. Preserve the distinction between global worker occupancy and access to one user's recording.
3. Move the checks used by rename and save behind a recording specific operation. Keep the check and protected mutation in the same critical section. The store uses a regular lock. Reacquiring it inside a queue helper while the caller holds it can deadlock.

**Acceptance.** A conflicting run returns the existing 409 response. Another owner cannot read or cancel the job. Cancellation leaves the previous result intact. A worker exception reaches the polling client. Saving during a conflicting change still fails cleanly. Verify shutdown releases the worker. No changes to the HTTP schema or job status strings.

### P0.2 · Give trackers a common contract

The task runner currently selects concrete classes, examines their types and knows how to handle each result. Introduce a small Python `Protocol`, a factory and adapters around existing trackers. Keep numerical routines as functions where state adds no value. Use composition for differences in capabilities. A tracker that cannot prepare frames ahead of time should not need to implement a fake preparation method.

Preserve the selection order in [the worker](src/web/services/tracking_jobs.py).

1. Try [TrafficTracker](src/core/traffic.py) first, including for a single selection.
2. If that fails with multiple selections, use [JointTracker](src/core/joint_tracker.py).
3. For a single selection without a traffic tracker, try [MotionLock](src/core/motion_lock.py), then [HybridSingleObjectTracker](src/core/hybrid_tracker.py).

Have the factory return an initialized adapter. Define how it exposes initial samples, frame updates, optional preparation, earlier frame corrections and final statistics. Normalize one car and multiple cars to ordered samples without losing IDs. Keep source frame numbers distinct from elapsed tracker indices.

**Acceptance.** Exercise each engine, including fallback paths. Compare engine labels, boxes, states, observed flags, ReID hits, merge counts and recovered samples. Verify a resumed track keeps its prefix and that delayed revisions never overwrite measured observations. Preserve decode prefetch and cancellation. Benchmark before adding allocations in the frame loop.

**Algorithm boundary.** [IdentityGallery](src/core/reid.py) and the optional [appearance learner](src/core/appearance.py) already exist. The traffic tracker can learn appearance from a recording with multiple cars. A short recording may never reach a scheduled fit. Keep these states distinct from detector inference. Leave thresholds, feature learning, association rules and [grid proposal ranking](src/core/grid_detection.py) unchanged.

### P0.3 · Define a shared race data model

Start with a read path. Map one existing result into typed values and compare the original exports before changing any caller. A proposed dependency direction follows.

* **Presentation** owns React views, playback controls, localization and Canvas renderers.
* **Application** coordinates session loading, tracking, calibration and analysis. It decides when a job may run and when results become visible.
* **Domain** describes a session, vehicle identity, track geometry, timed observations, laps and telemetry. Keep it independent of FastAPI, React, OpenCV and storage paths.
* **Engine** supplies detection, tracking, ReID, calibration and measurement. Adapters convert engine output to domain values.
* **Infrastructure** supplies file access, video decoding, device selection and the native hosts. Compose concrete dependencies in [the application factory](src/web/api.py).

Decide which values are required at each level. A transponder could supply crossing times without a camera frame, world coordinates or a speed trace. Preserve missing measurements as missing. Keep a car ID distinct from a display name, and a lap number scoped to its car. Record whether a point was observed, recovered or estimated. Preserve the current units and precision at every existing boundary.

**Acceptance.** Read existing archives without migration or recalculation. A missing source video still permits reading stored results. Preserve the original archive members, source availability check, OpenAPI schema, CSV column order and JSON fields. Exercise an uncalibrated run, a single timed lap, two cars with overlapping lap numbers and incomplete distance data. Do not introduce a new file format in this phase.

### P1.1 · Reduce editor responsibilities

[Workspace](frontend/src/Workspace.tsx) still coordinates transitions, requests, playback and rendering. Extract one user action at a time. Begin with returning from calibration, then job completion and selection changes. Keep the return destination explicit and let one owner decide how the playhead, current car and selected lap change.

**Acceptance.** Reopen a draft and retain its editing step. Switch between raw and analyzed videos, then simulate a failed load. The prior session must remain usable and only one workspace should be visible. Verify that cancelling a scan, adding a manual box, redrawing, removing and renaming cars do not overwrite published results. Exercise the same flow in both languages.

### P1.2 · Type the analysis workbench incrementally

[AnalysisDesk](frontend/src/analysis/workbench/AnalysisDesk.tsx) assembles raw scripts inside an iframe. [Controls](frontend/src/analysis/workbench/controls.js) expose `window.mountDesk` and `window.desk`, while playback and renderers share mutable variables. The parent TypeScript compiler cannot type check these script strings.

Define the mount data and callbacks first. Move pure transformations into typed modules, following [alignment](frontend/src/analysis/workbench/alignment.ts). Then isolate playback state and extract the camera, map, telemetry and lap comparison renderers one at a time. Keep the iframe until a tested replacement can preserve focus, keyboard routing, layout and isolation. Keep user supplied names and recording data out of script source.

**Acceptance.** Compare the same positions in both speed units. Verify language and unit changes preserve the playhead. Check the [chart cache](frontend/src/analysis/workbench/channels.js) after resizing, changing pixel ratio, changing the active car or reference lap, crossing sectors and switching recordings. Keep animation callbacks and translation observers scoped to the current document.

### P1.3 · Automate browser regression coverage

The [frontend workflow](.github/workflows/frontend.yml) runs Node tests and a production build. The [engine workflow](.github/workflows/engine.yml) runs Python tests on Windows. The [browser exercise](frontend/tests/desk.browser.mjs) exports `checkDesk` and requires a caller. The current Node test pattern does not run it. The prior regression relied on a local harness. A fresh clone needs a browser runner and fixture before this exercise is reproducible.

Create a deterministic fixture using synthetic data with two comparable laps. Start an isolated server, open the fixture in English, pass the page to `checkDesk`, collect console failures and close the browser and worker even on failure. The current helper loops through four viewport sizes. Run that matrix or parameterize it for a smaller CI smoke test. Keep real recordings and model weights out of Git and public CI artifacts.

**Acceptance.** A broken language callback, a duplicated editor, an unexpected write or changed telemetry should fail the test. Deliberately introduce one failure locally to prove the check catches it, then revert that test mutation. Keep CI checks separate from public release actions.

### P1.4 · Make Windows upgrades reproducible

During the December refresh, a driver created an empty `NVIDIA Corporation/umdlogs` folder. The inventory scan in [Upgrade.cs](apps/windows/Upgrade.cs) rejected it. The first local update rolled back. Moving the confirmed empty log directory aside allowed the installer inventory to be rebuilt. The installed application reopened with its GPU extension and library intact.

Reproduce this in an isolated installation before changing cleanup. Add tests for an empty driver folder, a nonempty custom directory, linked paths, a running worker and a failed replacement. Preserve the existing safeguards for user files and custom folders. Compare the installed payload and shortcut targets after restart. Never test destructive cleanup on the working library.

Consider a separate build identifier containing the source commit and build number while retaining the public product version. Decide how the installer, manifest and release page expose this identity before implementing it. Keep old installers verifiable by digest.

### P2 · Explore other platforms and inputs

Once the domain can represent a timing only session, try a synthetic crossing log without video. Verify that lap comparison behaves sensibly when position or speed is absent. Use that evidence to decide whether a transponder adapter, live capture or mobile client is worth building. Keep platform runtime choices outside lap and timing logic.

## Verification checklist

Start with Python 3.11 and Node.js 22.18 or later. Use the isolated preview described in [Development](docs/Development.md). Keep test files under ignored local storage and work with copies of recordings.

1. Capture the baseline on the same machine and with the same input. Record the commit, device, frame range, car selections and options. Save the raw result, export digests and screenshots locally.
2. Run the focused commands below as needed. Finish with `python dev.py check` before handing off an implementation. The focused API command covers [Studio API tests](tests/test_studio_api.py). The full Python suite also includes [service tests](tests/test_web_services.py).

```powershell
python dev.py api
python dev.py tracking
python dev.py grid
python dev.py metrics
python dev.py web
python dev.py windows
python dev.py check
```

3. Compare full results and the OpenAPI document against the baseline. Hash CSV and JSON responses for the same saved recordings. On fresh imports, allow only the generated fields `video.id`, `bird.planeKey` and `bird.image` to differ when present. Investigate any other change before accepting it.
4. Run the browser exercise separately. Cover Report, Track Metric, Lap Analysis, Telemetry and Sessions at 1080 × 720, 1366 × 768, 1440 × 900 and 2560 × 1370. Check Escape, playback, units, language persistence and reopening an archive. Verify that browsing analysis sends no write requests.
5. For a change to native packaging, extract a private build, test a cold launch and reopen the library. Record which of CPU, CUDA, macOS and the native Windows host actually ran. Keep release publication and desktop installation separate from ordinary code validation.

### Historical comparison points

These are observations from the December validation. They are useful for comparison on the same fixtures, not universal pass thresholds.

* The full suite passed 234 Python tests and 88 frontend tests. Both GitHub workflows passed on the merged code.
* Three saved recordings contained 21 laps in total. The full result objects and export hashes matched the previous build.
* The local 0174 clip used a car named `3500GT`. CPU analysis found 53 calibration points and processed 2362 frames. The four lap times rounded to milliseconds were 5.335, 5.171, 5.369 and 5.349 seconds. Use full precision for automated comparison.
* The Hong Kong 2023 recording with Green and Red is useful for checking separate identities. The white car recording is useful for switching reports and checking presentation. These are private test inputs. The repository does not require them for routine unit tests.
* The telemetry exercise matched six readings at 201 positions for each of two units. The median input handler time fell from 0.9 ms to roughly 0.3 to 0.4 ms. This measures synchronous script work only. The [regression report](docs/Refactoring.md) explains the limitations.

### Useful tests by risk

* **Queue and writes.** Start with [service tests](tests/test_web_services.py) and [HTTP integration](tests/test_studio_api.py). Add deterministic tests that pause a worker before publication so a cancellation can be checked without relying on sleep intervals.
* **Vehicle identity.** Review [traffic cases](tests/test_traffic.py), [reacquisition](tests/test_reacquire.py), [appearance](tests/test_appearance.py) and [frame reading](tests/test_frame_reader.py). Compare identities through occlusion as well as total observed frames.
* **Timing and projection.** Use [session laps](tests/test_session_laps.py), [distance alignment](tests/test_chrono.py) and [overhead projection](tests/test_bird.py). Include an interval that begins after frame zero.
* **Editor and workbench.** Use [navigation](frontend/tests/navigation.test.mjs), [lap comparison](frontend/tests/lapComparison.test.mjs) and [workbench](frontend/tests/workbench.test.mjs) alongside the browser flow. Unit tests alone previously missed a broken language button.
* **Packaging.** Read [upgrade tests](tests/test_windows_upgrade.py) and [payload tests](tests/test_payload.py) before changing installer behavior.

## Release identity and handoff discipline

The refreshed Windows installer for `ef219b3` has SHA256 digest `4a443caf68481dd9a3fb0bf57d737df841274366d9fcbb83e4d26fc991f3afdf`. An earlier installer named v0.4.6 used `ce159ff` and digest `a11a879dc098d17ad1db7157bd0e286cd13cdffe05b82229e7765946e5f39dd8`. Check the digest when reproducing an issue. The tag moved during that refresh. Treat this as a historical exception to [the release policy](RELEASING.md).

For future implementation work, keep each review focused on one behavior boundary. Include the tests run, baseline differences, remaining risks and a rollback that preserves recordings and saved sessions. When a change affects a persisted format, stop and design compatibility separately. Update this handoff when a proposal ships so the next maintainer can distinguish completed work from ideas.
