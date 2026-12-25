# RC Track Studio engineering handoff

**System rebuild from 94622bc, in progress.** Branch `refactor/unified-architecture`, local only. Start with the [target ownership](docs/Architecture.md#system-rebuild-from-94622bc), the [register R53-R67](docs/ProjectChecklist.md#system-rebuild-from-94622bc) and the [evidence](docs/ReviewVerification.md#system-rebuild-from-94622bc). The catalogue is now `run-library-v6.sqlite3`. It starts empty, older files stay untouched and there is no migration. Deploy the client and engine together. Return both to 94622bc for rollback. The legacy review, offline HTML export, manual Live tracker and accounts are deleted with owner approval. [metrics.py](src/analysis/metrics.py) and [timing.py](src/analysis/timing.py) are the only sources of Run values and laps, and the client only loads them. Not verified: a physical camera, Windows, Windows packaging, a GPU and several cars at once. Notes below describe earlier milestones and can name deleted files.

**Windows 0.4.19 published.** [Release](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.19) from main `889e965`. See the [release checks](docs/ReviewVerification.md#windows-0419-publication). Earlier pending delivery notes below describe intermediate builds. This version creates a separate catalogue. Retain the prior app and Library for older Sessions. The local Windows policy blocked the extracted desktop launcher. The existing 0.4.18 installation was retained.

**Workspace and import cleanup through 4d3ec94.** See [ownership](docs/Architecture.md#workspace-ownership) and [checks](docs/ReviewVerification.md#workspace-and-import-cleanup-from-488ce18). Use the matching engine and client. Startup recovery requires active jobs to carry their Session and Run IDs. Previously saved receipts still use the original binding checks. No schema change. Return both components to 488ce18 for rollback. Windows release verification remains open.

**Shared vehicle assignments and React analysis through fd4b90b.** See [ownership](docs/Architecture.md#vehicle-assignment-and-analysis-reports) and [R43-R47 evidence](docs/ReviewVerification.md#replacement-from-5d6b4cd). Deploy the client and engine together. Rebuild experimental tracking results without explicit bounds or car IDs. The catalogue schema did not change. Roll back both components to 5d6b4cd if needed. The older Windows candidate excludes this replacement. Full discovery had one blocked upgrade test (WinError 4551) and 781 passes. The Windows delivery gate remains open.

**Workspace consolidation through b21dd70.** See [R38-R42](docs/ProjectChecklist.md#workspace-consolidation-from-feeb978) and [checks](docs/ReviewVerification.md#workspace-consolidation-from-feeb978). Frontend only. Rebuild the client from feeb978 to roll back this group. The Windows release gate remains open.

**Retirement after c2095b4.** See [R26-R37](docs/ProjectChecklist.md#retirement-from-c2095b4) and [evidence](docs/ReviewVerification.md#retirement-from-c2095b4). Use the client and engine together. Roll back both to c2095b4 if needed. The catalogue schema did not change. The older 0.4.19 local build excludes this work and must not be shipped. Regenerate the build and rerun release checks on the integration source before publication.

**Windows 0.4.19 candidate**. See [preflight evidence](docs/ReviewVerification.md#windows-0419-candidate) and [delivery checklist](docs/ProjectChecklist.md#windows-delivery-after-the-refactor). The local 7593568 candidate passed automation and isolated package checks. Keep 0.4.18 installed pending reference verification and publication. Local release notes are in `local_data/release-inputs/notes-0.4.19.md`. Keep README download links on the published version until the new assets are available.

**System review from `84b3b26`.** Start with the [decisions](docs/Architecture.md#system-review-from-84b3b26), [delivery register](docs/ProjectChecklist.md#system-review-from-84b3b26) and [measured checks](docs/ReviewVerification.md#system-review-from-84b3b26). This branch now creates `run-library-v5.sqlite3` in one transaction. Keep all older libraries intact. Use a fresh folder for a development build before `341cf86` that used an intermediate v4 checksum. There is no migration. Use the matching old checkout and library together for rollback. No release or installed copy has changed.

**Shared vehicle editing, clocks and reads through 9048214.** Run results include stable replay links. A single-source Run is checked again before opening. See the latest verification notes for offline retry, vehicle picker collisions and temporary package calibration limits. Online and offline Car records share selection with the comparison table. The shared playback clock owns media readiness and clip completion. Only a complete lap can advance automatically to another part. Newly created named cars default to local photos in both workflows. Updating an existing ID without a scope keeps its current flag. The recording rename dialog explains why an alias leaves the vehicle library unchanged. Start with the [current rules](docs/Architecture.md#shared-vehicle-directory-and-report-recovery), [remaining work](docs/ProjectChecklist.md#shared-business-rules) and [focused checks](docs/ReviewVerification.md#shared-vehicle-directory-and-report-recovery). Prioritize shared business logic and clarity over small performance differences. Keep development tests focused. Windows delivery stays pending until the system goal and release checks are complete.

**Editor and replay review from e8535eb.** The tested source is 7242a95. See [editor ownership](docs/Architecture.md#editor-and-replay-lifetimes), [priorities](docs/ProjectChecklist.md#editor-and-replay-priorities) and [verification](docs/ReviewVerification.md#editor-and-replay-review). Use the client and server together. The new initial read requires the selected Run headers. Return to e8535eb as a pair for rollback. The catalogue did not change.

Concurrent edits are checked on read and save. There is no background synchronization between windows. Keep vehicle input and naming shared while preserving separate clocks and undo histories. Profile editor opens against a contemporaneous control before claiming a latency gain. The isolated Live lock control identifies a busy database but does not explain the historical 503. Physical camera work, tracking research and model training remain paused. The notes below describe earlier milestones.

**Track recognition** · D3 and reviewed D4 build on `2df2d8c`. See `b0222e6` for controls, `3005e73` for matching, `941ba12` for decisions and `2cac68e` for review. Read the [plan](docs/DigitalTrack.md) and [checklist](docs/ProjectChecklist.md#assisted-track-recognition). Never treat matching grid indices as common landmarks. Keep review separate from identification, preserve map history and recheck every input before writing. Test the two calibrated private camera views as well as the three recording regressions. Keep all media outside Git.

**Live Run** · Start with the [delivery plan](docs/LiveRun.md) and [checklist](docs/ProjectChecklist.md#live-run-and-shared-analysis). Automatic timing requires a scope and reserves one Run before calibration. The earlier contract that created Runs on admission and closed them when the track emptied has been removed. A Live Run owns its recording policy and timing scope separately. Keep measurements in the local catalogue. `RunWorkbench` reads committed passages independently of capture and adapts recorded results in memory. The Windows camera reuses a confirmed finish only in a matching view. The owner catalogue stores one default per camera and pinned revision, or per camera and Session when unpinned. Read older camera marks only for their original Live Run Session. Keep automatic reuse separate from an explicit redraw. Live detection uses CPU. Verify scope, loss, timing continuity and review against the [practice guide](docs/Practice.md#automatic-practice-timing).

**Source 0.4.18** · [Architecture](docs/Architecture.md) · [Activity workspace](docs/ActivityWorkspace.md) · [Delivery checklist](docs/ProjectChecklist.md)

**Platform builds** · [Windows 0.4.18](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.18) and [macOS 0.4.13](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.13-macos). Windows now includes the SQLite library, Python module and native extension. Build the runtime again when upgrading from 0.4.7. Follow [Releasing](RELEASING.md) for platform releases.

**Desktop camera recovery · Windows 0.4.15.** Branch `fix/live-camera-readiness` starts at `0461f86` and includes the map branch. Read the [camera checklist](docs/ProjectChecklist.md#desktop-camera-recovery) and [workflow](docs/Practice.md#automatic-practice-timing). In `365bc1a`, desktop identity controls entry visibility. Retry status and device reads with bounded delays. Never replay a capture command on a failed response. In `4b5b86b`, opening a Windows camera previews before timing or recording. Verify actual DirectShow startup and transition latency on hardware before publishing. Windows 0.4.14 predates these fixes.

**Guided live timing · Windows 0.4.15.** From `1086edf`, see [practice setup](docs/Practice.md#automatic-practice-timing) and [verification](docs/ProjectChecklist.md#guided-live-timing). In `072b963` the capture thread admits only a clicked observation track in selection mode. In `bf0ced0` the camera can build a temporary metric reference and stop timing after sustained view loss. In `934520f` the UI requests selection mode even when the user marks the area manually. Keep legacy clients compatible. Do not publish a detected view as a Digital Track revision. Verify hardware before release.

**Windows 0.4.14** includes [automatic practice timing](docs/Practice.md#automatic-practice-timing). Review [learning evidence](docs/IdentityStorage.md#live-learning-verification) before changing identity rules. The mode remains experimental. Keep manual recording available. The Mac release remains separate.

**Windows live camera · 0.4.13.** See [camera setup](docs/Practice.md#record-with-a-windows-camera) and the [delivery checklist](docs/ProjectChecklist.md). The desktop API enumerates video devices via DirectShow. Start a local capture by device ID. The phone option uses a separate RTMP receiver. Keep the local path free of network listeners. The camera tests substitute only the physical input and keep FFmpeg and Run import active. The Mac test branch also contains separate analysis changes that are outside this Windows release.

**Queue and recovery.** P0.1 and its reliability fixes are on `main`. See `c25fd7a` for queue ownership, `286fd41` for recent terminal snapshots and `ccce083` for recovery of interrupted track publications. Read the [queue validation notes](docs/TrackingQueue.md) before reverting any of these changes.

**Run replay in 0.4.12.** Windows and macOS shared the same source at `ef5e6e5`. Open Run overview for source playback, a collapsible car summary and a live G circle. Lap Analysis combines lap selection, two video views, sectors, maps and telemetry. Only the focus and reference use video decoders. Additional laps overlay measured traces from the same source. Read [verification and rollback](frontend/README.md#run-replay-verification) before editing the workbench.

**Local verification.** Start with `python dev.py changed` for current edits. After committing, include the branch with `python dev.py changed --base origin/main`. The [four levels](docs/Development.md#choose-a-check) keep routine work focused. Preserve all [release checks](RELEASING.md#release-verification).

**Race data.** Commit `81f18f2` completes the P0.3 read path on the development branch. Review the [analysis boundary and validation notes](docs/RaceDomain.md) before adding a consumer or a new source.

**Run analysis · 0.4.9.** Baseline `389fc05`. Drop a video on Sessions to create a dated Session and Run 1. Link video adds a source to a chosen Run. All Studio analysis, report navigation and exports require a source link. Historical snapshot endpoints have been removed. Released 0.4.8 builds retain their earlier navigation. See [Session navigation](docs/Architecture.md#session-navigation) and [verification](docs/ActivityWorkspace.md#run-import-verification).

**Activity workspace · 18 December 2026.** Windows 0.4.15 adds metric map editing and manual camera registration. Read the [workflow](docs/ActivityWorkspace.md) and [evidence](docs/ProjectChecklist.md#map-review-and-registration). Windows 0.4.14 predates these changes. Combined analysis remains future work.

**Run imports in 0.4.10.** Preserve the three [drop targets](docs/ActivityWorkspace.md#start-with-a-video). For an open Session, use `POST /api/activities/{key}/runs/import` with the observed version and uploaded asset ID. Keep the Run and first source in one transaction. Verify a stale edit, concurrent requests and a failed write with [API tests](tests/test_activity_api.py). Exercise both entry points in [Chrome](frontend/tests/runActivities.mjs).

**Recoverable deletion in 0.4.10.** Confirm both Session and Run removal. Keep original media and work directories intact. See [Trash and restoration](docs/Architecture.md#trash-and-restoration) and [user steps](docs/ActivityWorkspace.md#delete-and-restore). Older builds cannot list Trash. Restore any needed entries before switching back.

## Start here in a new workspace

Read [agent responsibilities](AGENTS.md) and the latest user request first. Check the actual branch, edits and recent work from other devices. Remote references may be stale. The activity baseline was `f349167` above `81f18f2` and `6c2d88b`. Commit `3ef6fb2` made new Run names optional. Check [the 0.4.8 validation record](docs/ActivityWorkspace.md#windows-verification) before changing these contracts. The older engineering roadmap below has its own priority numbers.

```powershell
git status
git branch
git log 6c2d88b..HEAD
git log HEAD..origin/main
git show HEAD:VERSION
```

Read [Development](docs/Development.md) for setup, [frontend notes](frontend/README.md) for module ownership and [Releasing](RELEASING.md) before release work. Keep the tracking lab separate.

## Deferred research from the earlier handoff

**P0.5e and P0.5f · Continuous learning.** Read the [learning plan](docs/IdentityStorage.md#continuous-learning-plan), [verification and rollback](docs/IdentityStorage.md#live-learning-verification) and [checklist](docs/ProjectChecklist.md). From `7705bdd`, `e1119bb` keeps bounded appearance evidence in each open Stint. Commit `fcf6c8a` confirms staggered arrivals and freezes learning after a gap. Tracks 45 and 54 in the Hong Kong window starting at second 10 now resume numbers 1 and 5. Both individual and simultaneous reference masks retained 28 of 28 dominant numbers. This is one camera with controlled gaps. Durable recognition, correction examples and model training remain separate stages.

**P0.5c · Dense traffic.** Continue on `feature/continuous-timing`. Read the [replay procedure and evidence](docs/IdentityStorage.md#dense-traffic-verification) and [checklist](docs/ProjectChecklist.md). From `565a766`, commits `431bccd` and `69b95ab` add weak colour measurements, reciprocal return checks and protection against stale motion predictions. All four earlier failures recovered their original dominant numbers. The 28 individual masks on the Hong Kong field retained 28 numbers, up from 12. The single car result remains 39 of 40. No lap spanned a full mask in the final traffic tests. These results use recorded detections with controlled gaps.

**P0.5d · Live ReID.** From `62efe0c`, `c78c696` compares liveries across similar apparent sizes. Commit `9337c49` keeps a missing rival in the decision when lane evidence drops. Read the [pair controls and rollback](docs/IdentityStorage.md#concurrent-livery-verification) and [regression tests](tests/test_practice.py). Both red cars now recover their own numbers at second 13 in the original simultaneous mask from second 8 to 12. Across fourteen simultaneous red and green masks the dominant number survived 27 of 28 times. With only one red car returning, the absent number was taken once in twelve trials before and never after. Nine of those trials still lacked a correct return.

**Next identity check.** Collect another labelled scene before tuning thresholds. Verify all nineteen natural Hong Kong Stints. Revisit the [short gap controls](docs/IdentityStorage.md#recorded-comparisons) where neither build recovered both red numbers in six simultaneous windows. Check the loss of reported positions during confirmation and keep both absence controls. In P0.9 keep shell identity separate from chassis and driver. Never turn an unconfirmed visual suggestion into a durable link across Sessions.

**P0.7 · Storage verified.** From `f2e3f7f`, `3e6624a` loads visible practice history in one SQLite snapshot. Commit `c6640a3` adds migration, concurrent reads and recovery checks. See [measurements](docs/IdentityStorage.md#historical-storage-verification) and [benchmark instructions](docs/Development.md#practice-storage-checks). The six car fixture contains 4320000 historical positions. The online copy belongs to the benchmark. A production backup still requires the complete library including media. Keep the current journal mode and preserve existing position tables.

**Next storage priority · P0.8.** Measure capture gaps, pending batches and lap commit latency during sustained input. The slowest commit took 121.76 ms during concurrent checks. Compare normal operation with history reads and backup activity before attributing this delay to a particular cause. Exercise real camera loss, reconnect, low space, recovery and explicit shutdown. Retain the [writer](src/web/services/practice_writer.py) barriers and the [traffic controls](docs/IdentityStorage.md#dense-traffic-verification). Use disposable libraries. Keep media, model files and local data out of Git.

**Continuous timing · P0.1 through P0.4 implemented.** Coordinator maintains `feature/continuous-timing` from `668f03e`. Read the [architecture and development plan](docs/ContinuousTiming.md) and [checklist](docs/ProjectChecklist.md) first. These priorities are local to unattended practice. Preserve the existing manual phone and Windows paths. Use recorded inputs for routine verification. A real camera and a long soak require separate evidence. Start with the [verification record](docs/ContinuousTiming.md#verification-record). The earlier timing baseline is `ac2f010`. Follow P1.1 for capture health, recent exits and the dedicated timing board. Keep the feature experimental until P1.4. Review the short Stints in dense traffic before relying on field totals. Do not infer a camera measurement from the offline references.

**D1 and D2 · Coordinator · baseline `bbba0dd`.** On `feature/digital-track-registration`, plan `5d6812c`, editor `f4d595a` and registration `c41b7c5` implement the [map contract](docs/DigitalTrack.md#implementation-contract). Review [Sessions and Runs](docs/SessionPlan.md) before adding a consumer.

1. Before D5 or automatic acceptance, collect independent surveyed landmarks and held out captures before tuning. Include partial views, tile shifts, repeated barriers, different layouts at one venue and a surface without tiles.
2. Follow the [recognition plan](docs/DigitalTrack.md#recognition-architecture). Evaluate library identification separately from pose accuracy. The two real views tested here establish repeatability on one course only.
3. Keep manual records out of timing and spatial comparison. Preserve source data and earlier revision pins. Do not use a manual confirmation as an automatic acceptance label.

Use a separate branch and focused commits. Record baseline, tests, omissions, risks and rollback in the checklist. Follow the verification section below. Keep recordings and local data private. Wait for explicit authorization before merging, pushing, releasing or updating a desktop installation.

## Product direction and scope

Drivers want to compare laps, understand where they gain or lose time, and return to a saved session without running detection again. Computer vision supplies observations. A recording with no calibration or only a partial lap must still be useful.

Keep two workflows distinct.

1. **Prepare data.** Import a fixed camera video, choose the analysis interval, detect the RCP tile grid, adjust points or mark them manually, review the projection and finish line, select and name cars, then track.
2. **Use data.** Open the report, review Track Metric, compare laps, inspect Telemetry and export results. Opening a completed Run should read stored data. Opening a Run must not start vehicle detection or tracking. Older calibration data can trigger a track limits check in [Workspace](frontend/src/Workspace.tsx).

For the proposed refactor, preserve visible behavior, English and Simplified Chinese labels, data formats, API responses, export precision, tracking decisions and calibration mathematics. Treat detection accuracy work, model training and new features as separate projects. Future inputs could include EZLap timing, live camera feeds and external telemetry. They motivate the data model, but there is no approved integration or mobile delivery in this plan.

## Previous Windows release / v0.4.6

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
5. The worker reviews gaps, checks cancellation under the recording lock and publishes the result. The commit replaces the source's analysis row. A failed or cancelled rerun leaves the previous analysis. The UI [polls the job](frontend/src/analysis/useTrackingJob.ts) and opens analysis on completion.
6. [ResultService](src/web/services/result_service.py) loads raw tracks and calls [measurements](src/web/measurements.py). Projection uses its own lock. The [export routes](src/web/routes/exports.py) consume the same result service.

### Existing uses of Session

* [EditorState](frontend/src/library/recording.ts) contains a video, optional result, job and draft. This is transient UI state.
* Studio leaves historical ZIP archives and folder labels untouched. The API imports media into a Run before calibration, analysis or export. A raw asset ID only identifies an import candidate.
* [The workbench session](frontend/src/analysis/workbench/session.ts) converts results into display data. Observed samples supply measured telemetry. Incomplete distance traces fall back to the timeline. Distance comparison requires complete profiles, at least two laps, a usable projection and a valid reference path of 201 points.

* [ActivitySession](src/domain/activity.py) owns the ordered Runs for a visit. The workspace uses `/api/activities`. Studio does not register `/api/sessions`.

## Proposed roadmap

The priority groups describe impact. Use each numbered item as a review boundary. P2 depends on the data model work. Start with tests around the current behavior. Avoid combining the queue, tracker and data model changes in one review.

### P0.1 · Encapsulate the job queue

**Integrated in v0.4.7.** [Tracking routes](src/web/routes/tracking.py) request public snapshots and detection through [TrackingJobs](src/web/services/tracking_jobs.py). [Car renaming](src/web/routes/results.py) uses the same recording guard. The original review sequence follows for comparison with the baseline.

1. Characterize status lookup, cancellation and listing with two owners. Then move these three operations into `TrackingJobs`. Candidate methods are `status(owner, job_id)`, `cancel(owner, job_id)` and `active(owner)`. Return public snapshots without the owner, event or other private fields.
2. Move detection submission behind a queue method. Keep frame searches and tracking on the same worker. Preserve the distinction between global worker occupancy and access to one user's recording.
3. Move the checks used by rename and save behind a recording specific operation. Keep the check and protected mutation in the same critical section. The store uses a regular lock. Reacquiring it inside a queue helper while the caller holds it can deadlock.

**Acceptance.** A conflicting run returns the existing 409 response. Another owner cannot read or cancel the job. Cancellation leaves the previous result intact. A worker exception reaches the polling client. Saving during a conflicting change still fails cleanly. Verify shutdown releases the worker. No changes to the HTTP schema or job status strings.

### P0.2 · Give trackers a common contract

The [shared factory](src/core/tracker_factory.py) returns an initialized adapter to [the worker](src/web/services/tracking_jobs.py), its only caller since the manual Live tracker was retired. The Tracker protocol exposes ordered initial samples, frame updates and final association statistics. An optional preparation callback binds once during selection. The worker may prefetch only when preparation is available.

Preserve the selection order.

1. Try [TrafficTracker](src/core/traffic.py) first, including for a single selection.
2. If that fails with multiple selections, use [JointTracker](src/core/joint_tracker.py).
3. For a single selection without a traffic tracker, try [MotionLock](src/core/motion_lock.py), then [HybridSingleObjectTracker](src/core/hybrid_tracker.py).

Keep source frame numbers distinct from elapsed tracker indices. [Late corrections](src/core/tracking_samples.py) preserve measured observations and the prefix of a resumed track. See [the two-recording comparison](docs/ReviewVerification.md#tracker-adapters).

**Acceptance.** Exercise each engine, including fallback paths. Compare engine labels, boxes, states, observed flags, ReID hits, merge counts and recovered samples. Verify a resumed track keeps its prefix and that delayed revisions never overwrite measured observations. Preserve decode prefetch and cancellation. Benchmark before adding allocations in the frame loop.

**Algorithm boundary.** [IdentityGallery](src/core/reid.py) and the optional [appearance learner](src/core/appearance.py) already exist. The traffic tracker can learn appearance from a recording with multiple cars. A short recording may never reach a scheduled fit. Keep these states distinct from detector inference. Leave thresholds, feature learning, association rules and [grid proposal ranking](src/core/grid_detection.py) unchanged.

### P0.3 · Define a shared race data model

[Trajectory CSV](src/analysis/trajectory_csv.py) reads the result payload directly and assigns laps to frames itself. JSON and stored results retain all original fields. Keep the following dependency direction as the work continues.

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

[AnalysisDesk](frontend/src/analysis/workbench/AnalysisDesk.tsx) owns a scoped shadow root. [ReportView](frontend/src/analysis/workbench/ReportView.tsx) binds React controls to [report commands](frontend/src/analysis/workbench/report.ts). The host disposes both players and the resize listener on exit. Keep computed charts, timing and keyboard behavior covered by the production module tests and browser fixtures.

**Acceptance.** Compare the same positions in both speed units. Verify language and unit changes preserve the playhead. Check the [chart cache](frontend/src/analysis/workbench/channels.js) after resizing, changing pixel ratio, changing the active car or reference lap, crossing sectors and switching recordings. Keep animation callbacks and translation observers scoped to the current document.

### P1.3 · Automate browser regression coverage

The [frontend workflow](.github/workflows/frontend.yml) runs Node tests and `python dev.py browser`. The latter builds the frontend, creates a [temporary recording](tests/browser_fixture.py) and opens the real API in Chrome. The [engine workflow](.github/workflows/engine.yml) runs Python tests on Windows.

The [desk runner](frontend/tests/runDesk.mjs) calls [checkDesk](frontend/tests/desk.browser.mjs) at four viewport sizes. The [activity runner](frontend/tests/runActivities.mjs) verifies Session switching, independent source links, pinned revisions and quick import. The fixtures supply known tracks. Continue to test real tracking separately on private copies. Keep recordings and model weights out of Git and public CI artifacts.

**Local validation.** Changing the displayed speed in a disposable copy of the production bundle failed the first telemetry assertion. Chrome and the API shut down after the failure. The original build passed. The frontend workflow passed on GitHub Actions at `60c0d2a`.

### P1.4 · Make Windows upgrades reproducible

During the December refresh, a driver created an empty `NVIDIA Corporation/umdlogs` folder. The inventory scan in [Upgrade.cs](apps/windows/Upgrade.cs) rejected it. The first local update rolled back. Moving the confirmed empty log directory aside allowed the installer inventory to be rebuilt. The installed application reopened with its GPU extension and library intact.

Reproduce this in an isolated installation before changing cleanup. Add tests for an empty driver folder, a nonempty custom directory, linked paths, a running worker and a failed replacement. Preserve the existing safeguards for user files and custom folders. Compare the installed payload and shortcut targets after restart. Never test destructive cleanup on the working library.

Consider a separate build identifier containing the source commit and build number while retaining the public product version. Decide how the installer, manifest and release page expose this identity before implementing it. Keep old installers verifiable by digest.

### P2 · Explore other platforms and inputs

Once the domain can represent a timing only session, try a synthetic crossing log without video. Verify that lap comparison behaves sensibly when position or speed is absent. Use that evidence to decide whether a transponder adapter, live capture or mobile client is worth building. Keep platform runtime choices outside lap and timing logic.

## Verification checklist

Start with Python 3.11 and Node.js 22.18 or later. Use the isolated preview described in [Development](docs/Development.md). Keep test files under ignored local storage and work with copies of recordings.

1. While editing, use `python dev.py quick` for a smoke check or `python dev.py changed` for the affected modules. Inspect `--plan` when the scope is unclear. The default comparison excludes committed work. Use `--base origin/main` for a feature branch after fetching. Report which checks ran. A clean tree selects smoke tests.
2. Before integration run `python dev.py check`. Include `python dev.py browser` for interaction changes. For releases use `python dev.py release` once to cover both commands with a single frontend build, then complete the [release checklist](RELEASING.md#release-verification). The tool does not publish or install anything.

Apply the detailed comparisons below to affected workflows and every release. Capture a baseline on the same machine with the same inputs. Record the commit, device, frame range, car selections and options. Keep the raw result, export digests and screenshots local.

1. Compare full results and the OpenAPI document against the baseline. Hash CSV and JSON responses for the same saved recordings. On fresh imports, allow only the generated fields `video.id`, `bird.planeKey` and `bird.image` to differ when present. Investigate any other change before accepting it.
2. In Chrome, cover Run overview, Lap Analysis, video playback, telemetry and Sessions at 1080 × 720, 1366 × 768, 1440 × 900 and 2560 × 1370. Check Escape, playback, units, language persistence and reopening a measured Run. Keep the zero write assertion for [completed setup](tests/browser_fixture.py). Check older recordings separately on copies. A stored outline already satisfies the automatic limits check. Reopening it should issue no calibration write even when the original file omits the check flag.
3. For releases and changes to native packaging, extract a private build, test a cold launch and reopen the library. Record which of CPU, CUDA, macOS and the native Windows host actually ran. Keep release publication and desktop installation separate from ordinary code validation.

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
