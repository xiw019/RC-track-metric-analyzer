# Activity workspace delivery checklist

**Coordinator** owns this list. A checked box means verified in the integrated tree. Record the relevant commit, test and remaining caveat under Evidence. The working plan is [Sessions and Runs](SessionPlan.md). The [Digital Track design](DigitalTrack.md) separates catalogue work from mapping experiments.

## Assisted track recognition

Coordinator owns [D3 and D4](DigitalTrack.md) from `2df2d8c`. Keep tuning and evaluation data separate.

* [x] D3 · Seven frozen geometry cases and an external camera pair with eight independent visual labels. See the [benchmark](DigitalTrack.md#frozen-evaluation).
* [x] D4a · Retrieve metric layout candidates and report ambiguous or conflicting evidence.
* [x] D4b · Estimate rigid poses, check spatial support and reject stale inputs.
* [x] D4c · Preview, explicitly confirm or decline and preserve existing manual workflows.
Evidence from `3005e73`, `941ba12` and `2cac68e` includes the geometry controls, 52 focused Python tests, browser review and two calibrated views. See the [Windows release](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.17) for package and recording results. Roll back to manual alignment and retain the additive tables.

* [ ] Expand D3 with surveyed views at other venues before enabling automatic decisions.

## Live mode review

Coordinator reviews the full driver workflow in `aefd826` and the overhead editor in `f3ea952`. Record observed failures separately from recommendations.

* [x] Check capture, map reuse, timing, recovery, persistence, comparison and reopening against real recordings and disposable Sessions.

The [review](LiveModeReview.md) records the probes, evidence limits, acceptance checks and rollback sequence. Remaining work is proposed.

Coordinator starts L4.1 from `bec41df`. Keep older API clients compatible. Protect the desktop capture and return its actual state when a preference write fails.

* [x] Bind commands to a capture and distinguish arming from preference persistence.

L4.1 covers stale discard, stop, frame, scan and mark requests and preference faults in `test_windows_camera.py`. The browser submits a delayed discard from preview during a new recording and checks ownership again. Roll back the desktop client and optional header contract together.

Coordinator starts L4.2 from `146beb6`. A redraw replaces the live default for its scope. Published layouts and recorded reference snapshots remain immutable.

* [x] Invalidate superseded finish proposals and challenge local layout conflicts.

L4.2 checks a new rail, a shifted camera after redraw, a stale confirmation and unchanged view reuse. The 0174 browser replay completed placement, reuse and redraw. Keep the scoped snapshots if rolling back. Recheck the line manually on older builds.

Coordinator starts L4.3 at `4f8c00b`. The receiver owns phase changes. Preserve prior results while a map is unavailable.

Coordinator starts L4.4 at `9b973cd`. Explain admission and passage outcomes without relaxing selection or timing rules.

* [x] Explain obstruction, recovery, timing direction and selection expiry in the workbench.

Phase tests cover warmup, obstruction, loss and interruption. Selection tests verify that a missed choice expires without transferring permission. The reverse warning leaves the original passage equations unchanged. Roll back the status additions and UI together.
Coordinator starts L4.5 at `aaa5cde`. Keep preview private until timing begins. Preserve video through a map pause when continuous video is selected. Include interruption and review status in reopened results.

* [x] Define recording coverage and retain uncertainty through reopening.

L4.5 verifies playable parts on both sides of map loss and a correction after interruption in `test_practice.py`. Roll back the recording policy and labels together. Existing attached videos stay readable.

Coordinator starts L4.6 at `c3c5704`. Use a temporary catalogue for a synthetic eight hour workload. Keep hardware verification separate.

* [ ] Verify long sessions, device reconnects and resource limits on hardware.

* [x] Run `python -m experiments.live_storage` with a disposable library. The eight hour simulation wrote 1,296,000 positions, 8,640 laps and 288 Stints. Reopening, ordered pagination, trace sampling and SQLite quick check passed. Summary reads took 3.55 ms at the median and 5.97 ms at p95. This is a storage workload only.

Coordinator follows up on L4.3 using `7a956b4`. Separate accepting a camera alignment from reusing the projected line.

* [x] Accept a layout while leaving the timing line empty for manual placement.

The Windows camera fixture checks a third device, an accepted registration, an empty line and idle timing. The browser fixture verifies that review hides the editor and that accepting the layout alone restores it. The original confirmation still reuses the proposed line when valid. Roll back the new button and optional action together.

## Live finish on the overhead map

Coordinator starts from `aefd826`. Mark the timing line on the detected map. Keep timing and saved finishes in camera coordinates.

* [x] Verify the inverse transform, stale view handling, bilingual editor, camera fallback and saved line reuse.

Evidence includes the lens round trip in `test_live_track.py`, the guarded marks request in `test_windows_camera.py`, the English browser exercise and three Chinese 0174 Runs. The first completed lap took 5.335 s. Reuse and explicit redraw recovered both endpoints within 0.02 camera pixels on this replay. Hardware accuracy remains unverified. Revert the editor and its optional route parameters together. Existing coordinates need no migration.

## Saved finish defaults

Coordinator started from `971deea`. Implementation `d066488` ships in [Windows 0.4.18](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.18). A reused finish needs the same camera and a verified view. Keep cross Session reuse scoped to one pinned revision.

* [x] Check manual marks, a confirmed projection, an incompatible view, a different map revision and independent unpinned Sessions in `test_windows_camera.py`.
* [x] Verify the saved line remains inactive without a driving area in `test_live_track.py`. Replay 0174 across three Runs with manual setup, default reuse and a redraw. The playback source substitutes for the camera. Physical capture remains untested.
* [x] Keep the old camera marks readable. Roll back by ignoring the additive `live_finishes` table.

## Live Run and shared analysis

Coordinator owns [Windows 0.4.16](LiveRun.md) on `feature/live-run-workspace` from `5a1a6d4`. Keep each stage independently reviewable.

* [x] L1 · Explicit Run ownership, capture boundaries and measurement queries. Practice and live suites passed with 53 tests including view reuse and scoped reads.
* [x] L2 · Guided camera setup, timing scope, warnings and shared Run analysis. Chrome exercised both scopes, reload, continuing capture during lap comparison and reopening. The recording exercise checked four viewports and 2412 telemetry values.
* [x] L3 · Release regression, packaged validation, integration and publication. Record final evidence against the exact [Windows release](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.16) after verification.

**Evidence** · `6a0140a` owns the Run lifetime. During browser testing, manual views lacked an identity for comparing two laps. The regression in `e019825` verifies shared coordinates without a speed scale. All 42 practice tests passed. `1182aa3` adds the shared workspace. Preserve the hardware caveats and [rollback steps](LiveRun.md#ownership-and-recovery).

**Camera movement regression** · A forced shift during a real 0174 replay admitted an extra car while the view guard was confirming loss. Hold detection on the first mismatch and keep the existing confirmation interval. Check that two completed laps survive with one Stint. Send timed car boxes with their own preview frame to avoid drift between the status poll and live video.

## Windows 0.4.15

* **Coordinator** From `6e0098d` verify the release tree, packaged camera workflow, upgrade and public download. Follow [release verification](../RELEASING.md#release-verification). Keep private recordings and machine logs local.

## Desktop camera recovery

* [x] **Coordinator** From `1086edf` guide live track detection, show metric positions and guard against camera movement. See [guided timing evidence](#guided-live-timing).

* [x] **Coordinator** From `0461f86` on `fix/live-camera-readiness`, keep the camera action visible during startup, retry reads and separate live preview from recording. See [camera evidence](#camera-recovery-and-preview).

## Vehicle identity and streaming storage

Coordinator owns the [continuous learning plan](IdentityStorage.md#continuous-learning-plan) from `7705bdd`.

* [x] **Domain · P0.5e** Carry bounded trusted views across observation tracks within one Stint.
* [x] **Application · P0.5f** Delay disputed matches, require consistent evidence and prevent contamination after gaps.
* [ ] **Storage · P0.9** Add verified shell profiles and optional recognition across Sessions.
* [ ] **Identity · P1** Derive reversible examples from confirmed corrections.
* [ ] **Engine · P2** Benchmark a dedicated encoder with independent labels.
* [ ] **Verification · P3** Gate model promotion and exercise rollback.

Coordinator owns the work on `feature/continuous-timing` from `dd02e5f`. P0.5c uses `565a766` as its baseline. See the [identity and storage plan](IdentityStorage.md). Finish this before the dedicated board.

* [x] **Domain · P0.5a** Reconnect a unique returning observation track to its open Stint. Reject ambiguous and overlapping candidates.
* [x] **Application · P0.5b** Persist vehicle, Session entry and observation track identities. Preserve corrections and old libraries.
* [x] **Storage · P0.6** Queue position batches with bounded capacity, ordered durable event barriers and explicit failure handling.
* [x] **Verification** Compare ordinary and interrupted footage, old exports, simulated failures and the automated suite.
* [x] **Domain · P0.5c** Resolve the four Hong Kong return failures. Inspect nearby competitors, separate possible takeovers from splits and verify additional close passes.
* [x] **Domain · P0.5d** Starting from `62efe0c`, distinguish concurrent returns with similar paint. Preserve review for weak evidence.
* [ ] **Verification · Dense traffic** Review the six short simultaneous losses and confirmation delays. Label surrounding cars and verify similar liveries on a separate recording.
* [x] **Storage · P0.7** Benchmark migration, concurrent reads, online copies and recovery with synthetic histories from `f2e3f7f`.
* [ ] **Verification · P0.8** Test hardware exhaustion and recovery with sustained camera input. Correlate commit delays with frame gaps and writer backlog.

## Continuous timing

Coordinator owns this branch from `668f03e`. See the [plan and acceptance gates](ContinuousTiming.md). Keep these priorities separate from earlier activity work.

* [x] **Application · P0.1** Journal timing and rotate optional media. Verify recovery and bounded buffers.
* [x] **Domain · P0.2** Admit moving cars, retain short losses and return to standby.
* [x] **Domain · P0.3** Commit independent Stints and laps. Keep concurrent cars in one Run.
* [x] **Workspace · P0.4** Revisit identities conservatively. Expose automatic timing, saved results and corrections.
* [x] **Verification** Run the integrated suite and private CPU comparisons. Document unresolved limits.
* [ ] **Workspace · P1.1** Dedicated timing board with capture health.
* [ ] **Workspace · P1.2** Session dashboard and comparison by vehicle.
* [ ] **Application · P1.3** Review history during capture with independent navigation.
* [ ] **Verification · P1.4** Exercise real hardware and sustained recovery for eight to twelve hours.

## P0 · Event, Session and Run

* [x] **Domain · S1** Create a Session without an Event, map or media. Preserve identity through rename and Run reorder.
* [x] **Domain · S1** Cover split and shared clips, unknown synchronization, several cameras and local lap numbers.
* [x] **Application · S2** Persist optional Events, Sessions, Runs and source links. Reopen after restart. Isolate owners and reject stale writes.
* [x] **Application · S2** Verify interrupted transactions, explicit adoption, duplicate links, unavailable recordings and unchanged historical ZIP files.
* [x] **Application · S3** Track independent intervals in one recording. Protect the previous result on cancellation and avoid sharing mutable calibration or result files.
* [x] **Workspace · S3** Create, edit and reopen an activity. Link a recording to a Run, open the existing editor and return. Verify both languages and quick import through a default Session.
* [x] **Verification** Check the integrated tree with unit, API, production build, Chrome and private CPU regression evidence.

## P1 · Digital Track data foundation

Coordinator owns D1 and D2 from `bbba0dd` on `feature/digital-track-registration`. See the [map plan](DigitalTrack.md).

* [x] **D1** Review metric boundaries and exclusions, cancel safely and publish immutable corrections with source provenance.
* [x] **D2** Fit a camera to a pinned revision. Preview errors on independent landmarks, confirm and reopen. Reject stale inputs.
* [x] **Verification** Repeat the release suite and real recording checks. See [results](#map-review-and-registration).
* [x] **D3 and D4** Freeze the initial benchmark and require review. Collect surveyed data before automatic acceptance.

* [x] **Track Library** Create a Track and Layout, publish a revision and keep earlier geometry readable.
* [x] **Track Library** Validate metric geometry for Mini Z and a circuit without a grid. Keep tile spacing optional.
* [x] **Application** Pin an owner scoped published revision to an activity. Reject an unknown revision.
* [x] **Workspace** Select a saved revision or start with a venue name. Exercise the library in the browser.

## Workspace refinements

* [x] **Coordinator** Add Windows capture in `69e53d4` and `e148169` from stable `110fe13` and phone receiver `9d78a50`. [Camera tests](../tests/test_windows_camera.py) exercise FFmpeg, disconnection, discarded clips and Run import. [Chrome](../frontend/tests/runActivities.mjs) covers selection and saving after reload. Physical capture depends on the camera driver and desktop privacy settings. To roll back, save the Run, back up the Library and install Windows 0.4.12.

* [x] **Coordinator** Publish [Windows 0.4.12](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.12) from `ef5e6e5`. The previous Windows build was `09cef37`. See [verification](#evidence).

* [x] **Coordinator** Prepare Windows 0.4.11 from `01a2017`. Verify the installer, replay and upgrade against the [release checklist](../RELEASING.md#release-verification).

* [x] **Workspace** Combine Run overview, source replay and lap comparison. Baseline `2b4a91d`. See [replay verification](../frontend/README.md#run-replay-verification) for `a6b95f2` and `ded3b78`. Incomplete timing stays on the source timeline.

* [x] **Coordinator** Prepare Windows 0.4.10 from `9738b45`. Follow the [release checks](../RELEASING.md#release-verification) and [Trash recovery steps](ActivityWorkspace.md#trash-verification).

* [x] **Workspace** Keep Back to runs visible on narrow screens. Baseline `5bb2f13`. [Chrome checks](../frontend/tests/runActivities.mjs) verify button size and placement at 1366, 540 and 390 pixels and return to the selected Session. Revert this change independently of Trash.

* [x] **Application and Workspace** Confirm before moving a Session or Run to recoverable Trash. Baseline `ab86fed`. See [verification and rollback](ActivityWorkspace.md#trash-verification) for `d25cc44` and `8d17a87`.

* [x] **Application and Workspace** Save the Run and first source together when importing into an open Session. Baseline `39fbc26`. [API tests](../tests/test_activity_api.py) cover rollback and competing writes in `c67faf7`. [Chrome checks](../frontend/tests/runActivities.mjs) cover drag, file selection and stale edits in `503f950`. Uploaded assets remain reusable after a conflict. To restore the previous behavior, revert the client first and the API second. The schema is unchanged.

* [x] **Coordinator** Prepare 0.4.9 from `953e26c`. [Offline export tests](../tests/test_export_session.py) cover shared recordings and missing media at `5707d72`. Follow the [platform release procedure](../RELEASING.md).

* [x] **Workspace** Route direct video drops through a new Session and Run. Remove standalone analysis and snapshot controls. Baseline `389fc05`. See [validation and rollback](ActivityWorkspace.md#run-import-verification) for `3c98713` and `d2d2dc9`.

* [x] **Workspace** Make Sessions the starting point, scope analysis to the selected Session and separate saved reports from live Sessions. Baseline `44b0a46`. See [validation and rollback for `4078518`](ActivityWorkspace.md#session-home-verification).

* [x] **Coordinator** Prepare the 0.4.8 source version from `3ef6fb2`. See [architecture](Architecture.md) and [validation at `37dce90`](ActivityWorkspace.md#windows-verification). Platform releases remain separate.

* [x] **Workspace** Give new Runs a default name within each Session. The [API tests](../tests/test_activity_api.py) cover omitted names, collisions and reordering. The [Chrome exercise](../frontend/tests/runActivities.mjs) creates unnamed Runs in both languages and checks persistence. Baseline `a8126ab`. Reverting the change restores required input and keeps saved names.

## Developer workflow

* [x] **Coordinator** Add [tiered local checks](Development.md#choose-a-check) and change selection from `d4a1a60`. Preserve full release verification.

`d631591` adds the planner and runner. `241a26f` preserves empty environment values for Git on Windows. The [selection tests](../tests/test_qa_plan.py) include temporary repositories, conflicts and failed builds. The [timing reference](Development.md#local-timing-reference) records the baseline and six scenarios. On Windows, `python dev.py release` passed 302 Python tests and 96 frontend tests, built the frontend once and passed both Chrome exercises in 131.2 seconds. This tooling change did not run private footage, platform builds or remote CI.

To roll back, revert the environment fix and planner in that order and restore the previous documentation. Run the former check and browser commands separately.

## Later work

* [ ] **Mapping** Evaluate reference photos and surveyed control points.
* [ ] **Registration** Establish independent measurements and an ambiguity benchmark before automatic acceptance.
* [ ] **Analysis** Compare compatible Runs on a common path. Preserve the distinction between travel distance and reference distance.
* [ ] **Engine** Review tracker adapters separately from activity and map changes.

## Evidence

### Guided live timing

Windows verification on 18 December 2026 passed `python dev.py release` in 202.3 seconds. This included 380 Python tests, 100 frontend tests, the production build and both Chrome exercises. A separate simulated camera shift after two laps stopped timing, retained 5.336 s and 5.172 s, and allowed a new scan. The loss panel fit an 800 pixel window.

* **Selection** · `072b963`. The [practice tests](../tests/test_practice.py) verify no Run before a click, no earlier crossing, rejection of duplicate and expired choices, concurrent selections, brief absence and retirement after identity uncertainty. A candidate handle belongs to one visible observation track. The receiver alone starts a Stint on the next observed frame. Old clients can still request automatic admission without a detected map.
* **Geometry** · `bf0ced0`. The [live track tests](../tests/test_live_track.py) cover real grid fitting, a blank view, projection, occlusion, movement, stale results, cancellation and closing a clock on loss. Calibration assumes 50 cm tiles. Only a detected outer boundary can propose an area. Validate the line again after scanning. The guard samples fixed edges twice per second and requires three consecutive misses. It can miss small changes or react to prolonged obstruction.
* **Interaction** · `934520f`. The [Chrome exercise](../frontend/tests/runActivities.mjs) simulates ready and lost map states. Its featureless oval exercises actual scan failure, manual marking, explicit admission, reload and assignment. The right panel displays a reference JPEG with current positions. It can include cars present during calibration.
* **Private replay** · Chinese Chrome used 0174 as a camera input. Scans lasted about 2.3 to 24.6 seconds with the preview advancing. Starting the continuous driving segment at discovery and clicking a map marker produced a 5.335 s lap. A simulated obstruction closed the Stint with reason `track_lost` and kept the lap. Two initial looping trials lost the chosen track before completing the check. Do not carry a click across an identity break.
* **Recording checks** · Automatic admission retained all three position digests from the preview baseline. Replaying measured observations with selection enabled yielded one Stint in each of four separate tests. White and 0174 produced 13 and 4 laps. Selecting only green or only red in Hong Kong produced one complete lap each after the click. The CPU analysis fixtures matched all 21 original laps, positions, results, exports and JPEG bytes after normalizing generated references. Session recovery and Run restoration passed.
* **Recovery** · Revert the interaction, geometry and selection commits in reverse order. No storage migration is needed. Physical cameras, long sessions, CUDA, packaged builds and macOS remain unverified. This temporary map does not establish a verified track identity.

### Camera recovery and preview

On Windows, `python dev.py release` passed 374 Python tests, 100 frontend tests, the production build and both Chrome exercises in 204.7 seconds. The lens test passed despite a diagnostic from an empty OpenCL cache file. The three CPU recording fixtures matched all 21 laps, sample data, result and export bodies and overhead JPEGs after normalizing generated link IDs and image URLs. Run restoration and Session recovery after restart also passed.

* **Startup** · `365bc1a`. In 0.4.14 the action disappeared on the actual desktop and returned on refresh. The original request failure was not captured. Desktop identity now controls visibility. The Windows host requests a versioned document and the server prevents document reuse. Hashed assets retain normal caching. The native host compiled against the packaged WebView2 libraries.
* **Recovery** · [Chrome](../frontend/tests/runActivities.mjs) exercised web mode, the empty desktop library, a new Session, service and device failures with HTTP 503, automatic retries, live reload and manual save. A separate timeout exercise recovered on the second status read. Closing the picker cancelled device retries. No capture command ran during recovery.
* **Preview** · `4b5b86b`. The [camera suite](../tests/test_windows_camera.py) used FFmpeg with generated inputs. All four Windows modes delivered changing frames before any video output. Manual preview requires an explicit record request with its own preview ID. The capture thread releases and reopens the device before starting the new recording clock. Old clients that omit `preview` retain the previous API behavior.
* **Playback** · In Chinese Chrome, 0174 as a simulated camera produced 145 distinct automatic preview frames and 142 manual preview frames in separate short checks. Closing either left the original Session unchanged with no video output. White, 0174 and Hong Kong automatic timing reproduced 4122, 2171 and 10660 positions respectively with the same position digests as Windows 0.4.14.
* **Limits and rollback.** Physical camera startup, latency, disconnects on actual hardware, CUDA, macOS and packaged installation remain untested on this branch. Revert the preview commit to restore immediate manual recording while retaining startup recovery. Revert the startup commit separately to return to the original toolbar and host. No catalogue migration is needed.

### Map review and registration

Coordinator ran Windows CPU verification on 18 December 2026. The baseline `bbba0dd` passed 365 Python and 100 frontend tests in the 0.4.14 release run. The plan is `5d6812c`. Both feature stages ran `python dev.py release`, including TypeScript, a production build and both Chrome exercises.

* **D1** · `f4d595a` passed 367 Python and 100 frontend tests in 191.1 seconds. [Library tests](../tests/test_track_library.py) cover source changes, invalid islands, immutable parents and concurrent publication. Chrome checked review, cancellation, gridless editing, spacing and preservation of the original pin.
* **D2** · `c41b7c5` passed 371 Python and 100 frontend tests in 189.6 seconds. [Geometry](../tests/test_registration.py) and [API](../tests/test_activity_api.py) cover rotation, translation, scale diagnostics, reflections, insufficient points, independent residuals, old databases, concurrent confirmation, owner boundaries, changed inputs and restart. [Chrome](../frontend/tests/runActivities.mjs) checked matching, undo, preview, confirmation and reopening. Both languages ran. Alignment widths included 390, 768 and 1366. The analysis exercise covered four viewports and 2412 telemetry values.
* **Compatibility.** Compared the generated OpenAPI document to `bbba0dd`. All 46 paths remain unchanged. Three paths and five schemas were added. Two existing schemas gained optional source and parent fields. No required fields changed.
* **Recorded analysis.** Replayed copies at both stages with the established CPU selections. Full ranges were 0 through 2361 for 0174, 0 through 4265 for White and 0 through 1613 for both Hong Kong cars. All 21 laps, raw tracks, result bodies, CSV, JSON and overhead JPEGs matched the private reference after normalizing generated link IDs and image URLs. Restoring individual Runs and a Session after restart preserved the data. Additional Chrome checks on 0174 found one candidate, drew a manual box and cancelled tracking.
* **Continuous timing.** FFmpeg replay produced 4122 White, 2171 0174 and 10660 Hong Kong positions. All three position digests matched 0.4.14. The dense scene still has 19 automatic entries. This regression does not validate vehicle identities.
* **Physical views.** Two different recordings of the same visible rail arrangement used separate existing grid calibrations. A partial map from one view served as the reference. Five manually labelled pairs produced a mean fit residual of 24.5 mm. Four withheld pairs gave 43.4, 57.6, 40.2 and 8.1 mm, averaging 37.3 mm. The spread ratio was 1.00369. Both records reopened. Changing one calibration invalidated only that view. These are image correspondence errors on one course. No independent ground survey or automatic identification benchmark exists yet.
* **Resources.** After five warmups, 100 cached preview requests on the real pair took 21.8 ms median and 23.9 ms at the 95th percentile. Process working set was 102.3 to 102.6 MiB with 400 handles and three Python threads at all three samples. No Studio worker remained after shutdown. Longer operation, physical capture, CUDA, macOS, remote CI and packaging this branch were outside this run.

**Recovery.** Back up the Library. Revert D2 before D1 or switch back to the released build. Older code ignores the extra table and optional fields. Keep published geometry and registration history. Never restore over newer user measurements just to remove the editor.

### Vehicle identity and storage

* **P0.5e and P0.5f** · `e1119bb` and `fcf6c8a` retain trusted views, resolve staggered admission at seconds 10 through 12.5 and quarantine new samples. See [measurements and rollback](IdentityStorage.md#live-learning-verification). Simultaneous reference retention reached 28 of 28. In twelve short trials with one red car absent, correct returns rose from two to eight with no takeovers of the missing number. Keep separate counts for unresolved splits and missed observations.

* **P0.5d** · `c78c696` and `9337c49` resolve the original simultaneous loss at seconds 8 through 12. See [controlled losses and recovery](IdentityStorage.md#concurrent-livery-verification). Both red cars kept their numbers in three of six additional pair windows. When one stayed absent, incorrect takeovers fell from one to zero in twelve trials. Nine still require review. Single masks, normal playback, offline results and exports matched the earlier evidence.

* **P0.7** · `3e6624a` and `c6640a3` reduce history queries and exercise two legacy catalogues under concurrent reads, lap commits and SQLite backup. The six car copy preserved 4320000 historical positions and 30 concurrent lap commits. Read [verification and rollback](IdentityStorage.md#historical-storage-verification). A dedicated [small fixture](../tests/test_practice_storage.py) covers interrupted migration and retry. The extended test remains separate from daily checks.

* **P0.5c** · `431bccd` and `69b95ab` protect returns and reject inconsistent observations from adjacent lanes. See [traffic verification](IdentityStorage.md#dense-traffic-verification). For 28 individual masks, new dominant numbers fell from 13 to zero and possible takeovers by existing numbers from three to zero. Simultaneous loss still left one red return for review. Offline comparisons, automatic file replay and ten absence controls ran against disposable libraries. The full suite passed with 347 Python tests, 100 frontend tests, the production build and both Chrome exercises.
* **P0.5a** · `f285c2c`, `b2379df` and `fee1970` reconnect compatible observations. See [playback and artificial losses](IdentityStorage.md#verification). The single car exercise retained 39 of 40 identities. The traffic diagnostic retained the dominant number in 4 of 8 cases. Neither figure measures general recognition accuracy.
* **P0.5b** · `0ae928e` and `08054e1` persist the links and expose corrections. The [practice suite](../tests/test_practice.py) verifies migration and recovery. [Chrome](../frontend/tests/runActivities.mjs) reads the corrected history back after assignment.
* **P0.6** · `16e4e76` streams bounded batches. See [recovery](IdentityStorage.md#failure-and-resource-checks) and [storage scale](IdentityStorage.md#storage-scale). The integrated release suite, separate CPU references and automatic file replay passed at `fee1970`. A physical camera and a sustained practice day remain open.

### Continuous timing on the feature branch

* **P0.1** · `60c721b` and `81fc3d9` cover journal transactions, preview bounds, video rotation, retry and interrupted capture.
* **P0.2 and P0.3** · `5b6829e`, `e322d7d` and `ac2f010` cover presence, independent clocks, early passages and ambiguity. See [practice tests](../tests/test_practice.py) and [camera tests](../tests/test_windows_camera.py).
* **P0.4** · `8e0c50e`, `81fc3d9` and `09cc34f` implement vehicle recall, corrections and the desktop workflow. The [browser exercise](../frontend/tests/runActivities.mjs) checks automatic admission, reload, language switching, a Run without video and a persisted assignment.
* **Verification** · At `ac2f010`, `python dev.py release` passed 334 Python tests, 100 frontend tests, TypeScript, production build and both Chrome exercises in 179.5 seconds. Four viewport sizes covered the analysis workspace. The automatic workflow ran at 1366 × 768. An early browser check found a duplicate Run selector, fixed by separating the history container. One isolated run encountered a 422 from automatic grid detection on the synthetic oval during import. It did not recur in the subsequent isolated or integrated runs. No assertion was removed.
* The [private CPU comparison and recovery evidence](ContinuousTiming.md#verification-record) covers all three recordings. Automatic timing reproduced the four reference lap counts. Field identity and endurance remain open. Follow the [rollback procedure](ContinuousTiming.md#recovery-and-rollback). No release or installation change.

### Earlier releases

Windows 0.4.12 passed the [frontend](https://github.com/xiw019/RC-track-metric-analyzer/actions/runs/49942650070) and [Windows](https://github.com/xiw019/RC-track-metric-analyzer/actions/runs/49942650211) checks. Local release checks covered 308 Python tests, 100 frontend tests and both Chrome exercises. The packaged CPU engine reproduced the three recording baselines. WebView2 and CUDA verified playback, the G circle and cancellation on Windows 11. The Hong Kong pair exercised both languages and the expandable summary. Both public downloads matched the local files. Windows 10 was not tested. To roll back, close Studio, back up the Library and install [Windows 0.4.11](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.11).

Baseline `f349167`. See [Windows verification](ActivityWorkspace.md#windows-verification) for counts, comparison rules and exceptions. Follow [storage and recovery](ActivityWorkspace.md#storage-and-recovery) before rolling back.

1. **Domain** · `9dc1d6e` introduced the [activity model tests](../tests/test_activity.py). Timing without video is a model case only.
2. **Track Library** · `6b3eb88` added the [catalogue tests](../tests/test_track_library.py). Metric outlines can represent circuits without a grid. No accuracy claim follows from storing an outline.
3. **Application** · `179ff44` introduced the [activity API tests](../tests/test_activity_api.py). `f796272` protects identity and snapshot access when metadata is damaged. `b274eaa` gives a linked view its own alignment cache when an existing result fits the interval.
4. **Workspace** · `2ea7cd3` added the activity workflow. `f2b3547` exposes Run calibration in the library and keeps the active Session visible. See [frontend tests](../frontend/tests/activity.test.mjs).
5. **Verification** · `ed8839d` added the [Chrome workflow](../frontend/tests/runActivities.mjs) to the browser command. Follow the [verification levels](Development.md#choose-a-check) for local edits, integration and releases. Keep private comparisons local.
