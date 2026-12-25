# Activity workspace delivery checklist

## System rebuild from 94622bc

Branch `refactor/unified-architecture`. Baseline 47,410 production lines (Python 18,316, TS 8,400, TSX 19,443, JS 1,251) with CSS 9,977 counted separately. Eight roles reviewed the same fixed candidate read-only. See the [decisions](Architecture.md#system-rebuild-from-94622bc) and [evidence](ReviewVerification.md#system-rebuild-from-94622bc). Experimental data, legacy formats and internal APIs may be dropped without migration. Each replacement deletes the old path in the same stage.

Clone, dead code, dead CSS and unused dependency scans came back nearly empty. The remaining size is parallel features. The register is ordered by removed complexity against risk.

* [x] R53 Core. Safe retirements. Collapse the recorded read model into the CSV export, delete the implicit automatic Run, the unused report route, duplicate finish mark files, compatibility fallbacks and dead symbols.
* [x] R54 Client. One `useResource` read hook and a module cache for Events and Tracks. Remove dead locale keys. The route reducer and the write path were dropped because the three return paths and the eight writes already share one owner.
* [x] R55 Product, Client and QA. One analysis surface for a recorded Run. Gap repair and rename moved to the Cars step, export and finish editing to the desk header. The legacy review and the offline HTML export are deleted with owner approval. R64 restores the values that are no longer visible.
* [ ] R56 Architecture, Core and Client. Immutable analysis generations with a `lap` table written by Live crossings and by recorded publication. Retire `track_publication`, `measurement_index`, alias files, digest versions and the report cache. Setup moves into SQLite with an integer revision. The recorded half landed with `run-library-v5.sqlite3`. Live crossings still write `passages`, and the lap tables merge with R57.
* [ ] R57 Core and Client. One Run result and trace contract for Live and recordings. Delete the `RunSource` union, both row adapters and the duplicate lap shapes.
* [ ] R58 Core and Client. One observation and assignment log with one undo rule. Merge the Live Stint editor and the recording assignment form into one vehicle module outside `live/`.
* [ ] R59 Core. One timing clock for `Gate`, `LapDetector` and `LapClock`. Requires lap parity on both designated recordings, which are unavailable on the current Mac.
* [ ] R60 Core and Client. Owner decision pending. Retire the manual Live provisional tracker and accounts mode.
* [ ] R61 Client. Shared point canvas for the calibration, layout and camera editors. Product cut on parallel calibration methods stays open.
* [ ] R62 Core. Schema tidy. Merge source tables, trash columns, WAL, drop owner headers and fold `tracks.sqlite3` into the catalogue.
* [ ] R64 Product, Core and Client. One Track Metric panel for recorded, active Live and finished Live Runs. One Python metrics module computes lap, car and sample values and stores them at publication or on a crossing. The client loads and formats them and keeps only the reference-lap difference. Average lap excludes slow laps everywhere. Unavailable cells show a dash and columns never disappear.
* [ ] R65 Core, Client and QA. Default start line. When the driver has not placed one, the shared timing module picks the entry of the straightest stretch of the measured path in the driving direction and places a line across it. Store the line with a `default` flag, time laps from it and tell the driver that a default was chosen with a direct way to move it. A line the driver places always replaces it. Recorded Runs apply it at publication. Live applies the same function once the path or the pinned track outline is long enough. Verify on the oval fixture and the designated recordings.
* [ ] R66 Product, Client and Core. Automatic track recognition in both inputs. A recording starts recognition when it opens and Live starts it when the camera picture is usable, with no button press. When no track is found show one prominent shared notice that the track was not recognized and features are limited, name what is missing and link manual setup. Recognition logic stays unchanged.
* [ ] R63 QA, Quality and Performance. Verify each stage with focused checks, rerun the guard rails after large rewrites and record size and state counts.

Rejected after research. No query, store, chart, routing or code generation dependency. Each deletes less than the in-house consolidation. Localization stays a source-string dictionary. Tracker and ReID code stays unchanged while that work is paused.

## Workspace and import cleanup from 488ce18

* [x] R48 Client. Remove redundant editor decisions and state while preserving draft behavior.
* [x] R49 Coordinator and Quality. Share video upload, library reads and Session writes. Preserve explicit link confirmation and import isolation.
* [x] R50 Coordinator. Give the API transport sole ownership of JSON serialization for Live, recording and catalogue requests.
* [x] R52 Core, Architecture and Coordinator. Bind active jobs to their Session and Run and retire the second index read. Verify offline, missing and stale owners, interruption and camera takeover.
* [x] R51 QA and Quality. Verify the integrated flows and check removed consumers.

[Ownership](Architecture.md#workspace-ownership) and [regressions](ReviewVerification.md#workspace-and-import-cleanup-from-488ce18) cover these changes. The Windows release checks remain separate.

## Replacement from 5d6b4cd

* [x] R43 Client. Unify Live and recording vehicle assignment controls and workflow. Keep mutation scopes and undo semantics.
* [x] R44 Core. Retire positional car identity fallbacks and unused source methods. Protect real clip and clock behavior.
* [x] R45 Coordinator. Replace the imperative report shell and its bridge. Preserve chart and media lifetimes.
* [x] R46 Quality and QA. Check remaining consumers and verify the integrated build.
* [x] R47 Product and Coordinator. Distinguish literal vehicle names from actions and make lap and sector shortcuts keyboard accessible.

[Ownership](Architecture.md#vehicle-assignment-and-analysis-reports) and [verification](ReviewVerification.md#replacement-from-5d6b4cd) cover the shared directory, explicit metadata and the React report. Windows Application Control blocked the upgrade fixture on this machine. Keep the Windows delivery gate open.

## Workspace consolidation from feeb978

* [x] R38 Coordinator and Architecture. Share Run destinations and remove explicit-source forwarding. Keep offline reports and peer changes safe.
* [x] R39 Coordinator. Unify foreground operations and vehicle picks across camera and recording workflows.
* [x] R40 Coordinator, Quality and QA. Give editor dialogs and Session panels a single owner. Check navigation, recovery and drafts.
* [x] R41 Coordinator and QA. Replace separate range and selection updates with one recording draft. Verify delayed cancellation and rapid Live picks.
* [x] R42 Coordinator. Reuse the same analysis inputs for detection, change checks, navigation and tracking.

See [ownership](Architecture.md#workspace-ownership) and [verification](ReviewVerification.md#workspace-consolidation-from-feeb978).

## Retirement from c2095b4

* [x] R26 Client and QA. Shared plot layers and removed the per-frame overhead index. Checked sparse tracks and correction boundaries.
* [x] R27 Core. Shared the clip clock and media checks. Preserved previews for saved footage without a photo and blocked redirected folders.
* [x] R28 Coordinator. Moved the experiment tracker and test-only comparison filter out of Studio. Kept the shared matching solver.
* [x] R29 Architecture and Coordinator. Retired the duplicate full-history endpoint and separated lap pagination from capture.
* [x] R30 Coordinator. Removed API re-exports and the duplicate single-frame decoder.
* [x] R31 Product and Client. Unified photo status and suppressed requests for missing or deleted images.
* [x] R32 Coordinator and Quality. Sent Stint revisions instead of correction arrays. Verified ordered audit rows independently.
* [x] R33 Client. Shared the grid and tile reference frame. Tested failed image recovery and zoom.
* [x] R34 Coordinator. Retired duplicate account models and mapped web requests to the registered owner.
* [x] R35 Coordinator and QA. Removed the capture writer history reader and raw track lists from vehicle responses. Preserved diagnostic queries in tests.
* [x] R36 Coordinator. Reused snapshot retries for lap comparison and invalidated photo-only undo after peer deletion.
* [x] R37 Architecture and Coordinator. Removed routine account writes and rejected inconsistent photo provenance.

See [retirement verification](ReviewVerification.md#retirement-from-c2095b4). The earlier installer is stale.

## System review from 84b3b26

Coordinator owns the contracts, evidence and integration below. Keep original media, weights and earlier databases. Use disposable libraries. Algorithm research and physical camera work remain paused. Installation and publication follow the Windows delivery gate below.

| ID and owner | Evidence and cause | Change and retirement | Acceptance and risk |
| --- | --- | --- | --- |
| R1 Core and QA | RecordingStore checks frames but only assignments check track IDs. A duplicate ID doubles standings. A damaged measurement can block the Session. | Validate once before any projection. Reject damaged compact facts and repair them from the original generation. | Corrupt IDs give 409. A damaged Run stays pending. Other Runs remain usable. Recheck offline, stale and busy writes. |
| R2 Coordinator and Architecture | ActivityCatalogue, PracticeStore and vehicle services create tables on first use. Schema probes and implicit photo defaults depend on write order. | Install one fresh catalogue atomically. Store naming and photo scope on the vehicle. Remove optional table paths. | Roll back interrupted creation. Check recording first, capture first, anonymous numbers, correction, shell changes and reuse. Earlier libraries remain separate. |
| R3 Coordinator and Performance | standings loads a Session then queries sources and choices per Run. Vehicle visibility repeats source traversal. | Batch ordered visible links and timing facts. Preserve single Run write checks and exclude archived links. | Compare 1, 20 and 240 Runs, 0 and 20 laps each. Check adoption, pending, undo, aliases and shared media. |
| R4 Client and Product | TrackLibrary waits for the complete Session tree before showing the track controls. Alignment and recognition duplicate read lifetimes. | Request only available source labels when layouts need them. Keep manual editing independent. Share keyed reads. | Verify failure, retry, cancellation, both languages and reference selection. Keep writing policies separate. |
| R5 Coordinator and Quality | RecordedAnalysis still exposes snapshot Session aliases. The editor imports its own loader. | Retire obsolete consumers, aliases and unused selectors. Break the lazy import cycle. | Verify report identity, CSV, offline playback and production chunks. |
| R6 QA and Performance | Earlier integration records refer to different builds. | Recheck one fixed candidate and compare with the original controls. | Full Python, Node, TypeScript, production build, Chrome and 20 reopens per recording. Record limitations separately. |

### Integrated decisions

* R1 and R2 landed together locally in `3826012`. The architecture review reproduced a cross-source summary substitution. Quality reproduced non-text generation fields. `341cf86` binds facts to source and generation and isolates damage. `8349d8a` and `6fa549b` prevent silent removal of children. No migration is planned.
* R3 landed in `341cf86` and `8349d8a`. Keep per-Run write revalidation. The read path has a [query budget test](../tests/test_standings_scale.py). Live and recorded timing share adoption and display rules while retaining distinct clocks.
* R4 and R5 landed in `6c71dac`, `1e942bf` and `a503d37`. The client no longer loads full activity trees to draw maps. Keyboard retry and accessible import labels followed in `58f9b71` and `8867fa2`. The export tool still uses the full endpoint. One keyed reader owns cancellation for map choices and camera reviews. Alignment image errors can retry without closing the tool.
* R6 compares the [integrated results](ReviewVerification.md#system-review-from-84b3b26) against the starting branch. The earlier plans below are historical where they disagree with the [current ownership table](Architecture.md#system-review-from-84b3b26).

### Editor and replay priorities

The coordinator integrated three batches after e8535eb. The user moved large component simplification and retirement from fourth to second and allowed a shorter test cycle. Keep the failure, cancellation, ownership and recovery assertions. See [measured checks](ReviewVerification.md#editor-and-replay-review).

| Priority and owner | Evidence and completed retirement | Remaining work and gate |
| --- | --- | --- |
| 1 · R7 Client, Architecture and QA | Workspace mirrored edits to Studio and held a second video. d2c3320 captures on navigation, derives video and invalidates scans by setup. Five dialogs share one guarded save. | Trace the remaining job, report and calibration transitions in Workspace. Retire one owner only when cancel, stale-window, failed switch and retry keep the right draft and never issue a second write. |
| 2 · R10 Client, Core, Product, Research and Quality | 8272717 retires parallel player flags and render-time listener registration. 00405e0 removes duplicate setup actions, obsolete selectors and cached ranking decisions. a5034a6 and 7242a95 share ranking, sort and scan results. | b50a39b shares gesture handling with Live and removes the second Workspace key listener. Keep camera overlays independent of editing. Preserve retry, offline access and keyboard precedence. |
| 3 · R8 Performance and Core | 97679b8 replaces sequential detail and report opens with a versioned snapshot. Preserve the separate metadata and pinned refresh callers. | Verify actual latency on a quiet machine. Request count fell, elapsed time varied. Retain the peer-write check before considering any fast path. |
| 4 · R9 QA and Core | ff7a844 adds fixture-only diagnostics for catalogue errors. An exclusive lock explains a controlled 503. Normal overlap preserved both laps. | Keep the summary assertion. Record the cause if the original contention returns during mixed activity. No production retry or locking change without a reproduction. |

### Shared business rules

Favor a single business rule over small latency improvements. Use focused checks during development and preserve full release verification.

* [x] R7 · 8a5be08 and d4e8260 consolidate editor publication and remove the job hook's separate report failure, completion ref and callback synchronization effect. Cover cancellation, changed calibration, a replacement on retry and a terminal conflict.
* [x] R11 · b4223df and 2275570 share vehicle input rules, creation, directory rows and options across both workflows. Verify the same identity, new Session numbering, anonymous visibility, name conflicts, failed creation and undo. A successful creation selects the returned ID.
* [x] R12 · 1388941 keeps literal names and anonymous numbers distinct in Live, recordings and standings. The legend and review dialog share current lap resolution. Group only by the appropriate stable key within each scope.
* [x] R10 · b50a39b retires independent drag state in both camera views. Cover Escape in a time draft, manual entry, an unrelated pointer cancellation and selection after retry.
* [x] R13 · 1052a9d replaces repeated directory arguments and a separate photo scope query. Check split, rename, undo, stale writes, current visibility and name-only edits across Sessions.
* [x] R14 · 3be3b4b, f6c1d74 and ee8432d preserve rename proposals and reject stale recording selections and Live undo after concurrent edits. Validate at refresh and save.
* [x] R15 · 03cc21e and 077777b share retry, cancellation and video teardown across report and lap players. Check exit with a pending preview.
* [x] R16 · 5750e24 and f9791af remove capture store construction from standings and vehicle editing. Verify recording-only creation and rename with capture construction forbidden, and no Live journal queries after camera adoption.
* [x] R17 · 72d56b9 and 7433f63 retire the separate Live and replay seconds formatters and the standalone replay reader. Exercise preserved page navigation, cancellation, camera changes and standings failure followed by a delayed undo.
* [x] R18 · 2461159 and 6700b53 remove the direct saved Live route. Verify explicit timing selection, lost measurements, stale lists, preview without adoption, no candidates, keyboard return and a single clock without a picker.
* [x] R19 · f3f5e69 shares Session reads with camera recovery. Reject a different ID and a summary without Runs, retry, and cancel on camera changes.
* [x] R20 · Core and Quality reproduced a difference between the advertised and stored photo scope. VehicleDirectory now applies the same opt-in rule to both named creation paths. Preserve saved scope on name-only edits and check explicit opt-in from another Session.
* [x] R21 · Client and Quality retired two local preview states, duplicate end handlers and the pause before a clip handoff in 9cbe7f1. Check bounded looping, multipart progression, disposal of the previous element and leaving during a pending request.

* [x] R22 · 3622cbc retires the two-step car and lap callbacks in Car records. Keep both online and offline selection aligned with the timing panel and preserve memoized rows.

* [x] R23 · Product and Client found ambiguous named and anonymous assignment options. be5411b distinguishes them in both languages. Verify keyboard selection and undo by ID.
* [x] R24 · QA reproduced missing replay cameras after another window added and adopted a recording. a81f849 removes the cached Session camera prop from RunResults and the redundant candidate name. Recheck the selected media on retry and restore keyboard focus after a failed index read.
* [x] R25 · Architecture identified a direct single-camera entry that could still follow the old camera. 9048214 validates the current Session before opening that Run. Keep explicit source selection direct. The additional Session read is a cost to track.

### Windows delivery after the refactor

* [x] Integrate through PR #20 and publish [Windows 0.4.19](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.19) from main. See [verification and approved substitutions](ReviewVerification.md#windows-0419-publication).
* [x] Verify the public installer and checksum. Back up the previous installation and Library.
* [ ] Reinstall locally once the launcher is permitted to run. Verify shortcuts, desktop startup, Library and Run reopening.

## Current client priorities

### Application reorganization

The coordinator owns integration. Start at `aa89613` with the verified boundary editor in `38e0ac2`. Use disposable libraries. Keep existing private recordings, installed versions and user data intact.

The [review of 85ef227](Architecture.md#reorganization-review) supersedes the overlapping work lists. Keep the relational catalogue, original clocks, capture, timing, tracking, geometry and chart calculations. Protect user data and leave ReID experiments on hold.

* [x] **Foundation · QA and Core** Move the identity tests to versioned writes, cover stale exports, cancellation, restart and disconnected media, and reproduce divergent totals. Keep the mixed fixture with two views, two Live Stints and a shared file in another Session.
* [x] **Ownership · Core** Route recording operations through the owning Run, archive in place, retire asset writes and snapshots, separate alias and setup revisions and keep the raw Live journal. The shared ID and numbering infrastructure is in place. See the recovery and directory checks below.
* [x] **Client foundation · Client and Performance** Load Session details on demand, separate navigation from the open report, replace the iframe with an explicitly disposed analysis controller and prepare only the views needed on entry. Preserve focus, charts, keyboard actions and drafts.
* [x] **P0 · Core and QA** Publish one recoverable timing result per Run. Agree on the selected source, generation and readiness across Run, standings and exports. Test a busy writer, cache hit, restart, offline read and damaged alias. Verify that other Runs remain readable.
* [x] **P0 · Client and QA** Keep adoption and assignment writes visible until settled. Refresh the owning Session on success. Preserve the selected lap and focus on conflict. Test delayed success, 409 and 503 in two windows. Require versioned limits and overhead previews.
* [x] **P1 · Core and Client** Make the vehicle directory work without Live timing. Resolve identity in the summary and distinguish unknown, unavailable and explicitly unassigned states. Test recording-only creation, cross-Session naming, correction and undo.
* [x] **P2 · Product and Client** Give each Run one primary entry, separate replay angle from result preview and adoption, and review the current lap in place. Synchronize only with a known clock mapping. Preserve selection, range, drafts, jobs, keyboard and narrow bilingual layouts.
* [x] **P3 · Quality and Performance** Read the summary before loading traces. Retire duplicate request and state paths. Recheck the [measurements and failure cases](ReviewVerification.md#reorganization-review-at-85ef227) with matching fixtures. Track production code size separately from speed. Remove obsolete owners, legacy upgrades and unused UI rules. Splitting a file does not count as a reduction.
* [ ] **P4 · QA** Verify the whole branch, mixed Runs, both recordings, at least 20 transitions, sustained Live operation, offline media, recovery, separate windows, supported hardware and the packaged application. Distinguish replay, simulation and physical device checks.
* [x] **Legacy removal · Core, Quality and QA** [Removed the unused calibration editor and lap adapters](ReviewVerification.md#retiring-unused-measurement-code-at-3883fe1). Both recorded controls, crossing assertions and four-corner projection checks matched. Geometry checks now follow the remaining implementation.
* [x] **Client simplification · Client, Quality and QA** [Shared playback state and simplified report decisions](ReviewVerification.md#shared-replay-and-report-controls). Verified both recordings, offline playback, 225 Node tests and three Chrome fixtures. Physical camera checks are deferred at the driver's request.
* [x] **Editor simplification · Client, Product, Quality and QA** [Simplified playback, calibration, selection and dialogs](ReviewVerification.md#editor-and-session-recording-tools). Fixed hidden candidates intercepting clicks and focus loss after dismissal. Both recordings passed 20 exit and reopen cycles each and offline playback. Verified 226 Node tests, TypeScript, production build and three Chrome fixtures.
* [x] **Session recording tools · Architecture, Client, Quality and QA** [Shared source choices and camera numbering](ReviewVerification.md#editor-and-session-recording-tools). Track identification and alignment keep independent selections. Verified offline numbering, switching and 240 Run keyboard navigation at two widths.

**Current evidence.** See the [integrated checks](ReviewVerification.md#integrated-run-workspace) and [original recovery cases](ReviewVerification.md#recovery-and-client-checks). Both replays, paced lock recovery, generated ten-hour journals and a packaged worker restart passed. [Two-window capture checks](ReviewVerification.md#capture-ownership-at-d15728f) caught a preview Close deleting a later recording. The fix rejected all 18 missing or stale requests and preserved both recording controls. P4 remains open. The Windows portable window opened an empty library. A system warning blocked further interaction. Physical capture and unplug recovery still need supported hardware. Application Control blocked the latest installer upgrade test even though an earlier standalone run passed.

The [five-minute paced capture](ReviewVerification.md#sustained-capture-with-a-looped-input) saved and reopened one recording. Loop boundaries required repeated frames. Duration matched within 0.31 ms, with a residual one-frame count difference.

**Code reduction.** The [cleanup at `b5f55a5`](ReviewVerification.md#client-cleanup-at-b5f55a5) removed a net 140 production lines. Capture isolation added 46 lines. Retiring unused measurement code removed 296 and sharing playback and report logic removed another 244. The editor and Session cleanup removed 183 more. Production Python, TS, TSX and JS at `14fc404` total 49,020 lines, 1,415 above `38e0ac2`. The editor and offline snapshot still have distinct consumers. For each replacement, identify the old owner and callers, move the remaining users, delete the superseded path and compare behavior. Track new features, production deletions, tests and performance separately.

**Baseline and evidence.** At `aa89613` an unversioned assignment after undo returned 200, four stale downloads returned 200 and a 503 stopped polling after one request. [Mixed Run coverage](../tests/test_run_reorganization.py) uses a 390-frame synthetic oval, two non-overlapping Live Stints, two recordings and one shared file in another Session. The first candidate passed all six mixed cases and 122 focused Python checks including pinned exports. This covers app reopen, not power loss. Revert the new endpoints and client requests together. Original media and clocks stay independent.

At `38e0ac2`, 100 Sessions with 20 Runs each and a shared recording returned 590,092 bytes from the catalogue both at startup and on return. Chrome 159 on an i7-12700K at 1366 × 768 took a median 1,268.5 ms to enable the first Run, 482.8 ms to display the measured report, 850.2 ms to return and 76.8 ms to reopen it. Five browser contexts shared a server. Median sampled JS heap peak was 10.36 MiB. Device discovery was fixed. The source inventory before reorganization was 156 TS/TSX files (26,881 lines) and 105 Python files (18,561 lines), excluding tests, standalone JS and CSS.

Design around the driver's workflow. Use the previous app to identify useful behavior and compare outcomes. Its screens, API paths and storage formats can change. Session and Run ownership take priority over further report performance work. Tracking and ReID experiments are on hold.

* [x] **Coordinator** From `7f61efc`, establish [eight project roles](../AGENTS.md#project-agents) under the coordinator. Verified TOML fields, unique names and links, and checked the repository prompt with `codex debug prompt-input`. All eight roles completed read-only named-task drills using their TOML instructions. The media-switch scenario was hypothetical. Restore the role files and guidance together to roll back.

* [x] **Workspace and Verification** From `168f388`, [measure Run navigation and skip repeated slow-motion redraws](ReviewVerification.md#slow-motion-replay). Verified 150 frontend tests, production build and matching frame positions at four rates in Chrome.
* [x] **Workspace and Verification** From `168f388`, [reuse completed lap statistics and lap controls](ReviewVerification.md#live-lap-rendering) while refreshing current values. Verified 150 frontend tests, production build, all three Chrome exercises and the 1,000-lap profile.
* [x] **Workspace and Application** From `418f0fb`, [trace Run and source ownership](Architecture.md#reading-a-run-on-the-development-branch). Verified 24 domain, API, review and video tests covering data-only Runs, two views and separate results for a shared recording.
* [x] **Workspace and Verification** From `418f0fb`, [unify lap reads and isolate Run selection](ReviewVerification.md#run-data-and-recovery). Verified 152 frontend tests, the production build, three Chrome fixtures and a 1,500-lap retry.
* [x] **Workspace and Verification** From `418f0fb`, [carry Session and Run ownership into the editor and resume jobs by available link](ReviewVerification.md#recording-job-recovery). Verified 152 frontend tests, the production build, three Chrome fixtures and recovery with two invalid jobs ahead of a valid one.
* [x] **Workspace and Verification** From `6bb2a10`, [reduce layout and update costs on long Runs](ReviewVerification.md#long-run-comparison). Verified 156 frontend tests, production build, three Chrome exercises and 1,500 and 5,000 lap profiles.
* [x] **Workspace and Verification** From `6bb2a10`, [reuse selected traces across comparison edits](ReviewVerification.md#long-run-comparison). Verified six unique reads, retry, cancellation and out-of-order results.
* [x] **Workspace and Verification** From `a915b1f`, [simplify lap buttons, language changes and the six-lap limit](ReviewVerification.md#lap-selection-and-language). Verified 156 frontend tests, production build, three Chrome exercises, bilingual phrase matching and two recording replays.
* [x] **Workspace and Verification** From `73f227d`, [reuse observed frames across editor visits](ReviewVerification.md#replay-preparation). Verified 155 frontend tests, the production build, three Chrome exercises and matching replay images on both recordings. Checked recalibration, corrections and gaps.
* [x] **Workspace and Verification** From `99d07d2`, [isolate Session search and retain it across recording visits](ReviewVerification.md#session-list-and-return-navigation). Verified 156 frontend tests, the production build, three Chrome exercises, 45 activity and review tests, both recording replays and the 1,000-Session and 500-Run profiles.
* [x] **Workspace and Verification** From `29bec30`, [return to the originating Run](ReviewVerification.md#return-to-a-run) from recording, saved timing and stopped Live timing. Verified 156 frontend tests, production build, three Chrome exercises, both recording replays, delayed history and camera recovery.
* [x] **Workspace and Verification** From `f9b392c`, [share the startup catalogue read](ReviewVerification.md#startup-catalogue) between job recovery and the Session list. Verified 156 frontend tests, production build, three Chrome exercises, both recording replays, both response orders, retry, account changes and camera takeover.
* [x] **Workspace and Verification** From `ca0dff3`, [recover a camera by its exact Session](ReviewVerification.md#live-camera-session-recovery). Verified 156 frontend tests, production build, three Chrome exercises, both recording replays, keyboard retry, stop and successive Session changes with simulated camera status.
* [x] **Workspace and Verification** From `4432d49`, [reduce background status requests during camera recovery](ReviewVerification.md#camera-status-during-session-recovery). Verified 156 frontend tests, production build, three Chrome exercises, both recordings, stop and switch latency, active preview and timing board cadence.
* [x] **Workspace and Verification** From `ff77535`, [rejoin Live while Events or tracks are unavailable](ReviewVerification.md#live-recovery-during-library-loading). Verified 156 frontend tests, production build, three Chrome exercises, both recording replays, error priority, protected editing and exact Run focus after retry.
* [x] **Workspace and Verification** From `77d19d8`, [browse Sessions and open saved timing while libraries load](ReviewVerification.md#saved-timing-during-library-loading). Verified 156 frontend tests, production build, three Chrome exercises, both recording replays, read-only access, retry and focus, missing and empty catalogues, and 4 and 500 Run profiles.
* [x] **Workspace and Verification** From `d6a11e0`, [defer layout of distant Runs](ReviewVerification.md#long-run-list-layout). Verified 156 frontend tests, production build, all three Chrome exercises, both recording replays, 500-Run profiles and keyboard navigation with variable-height rows.
* [x] **Workspace and Application** From `6e7c61e`, [unify Session and Run navigation and cancel stale recording reads](ReviewVerification.md#session-navigation-and-camera-takeover). Verified 156 frontend tests, the production build, three Chrome exercises, 45 Python tests, both recording replays, account switching, Live takeover and return latency.
* [x] **Workspace and Verification** From `7be3197`, [return to a Run while validating editing libraries](ReviewVerification.md#recording-return-and-library-validation). Verified 59 Python tests, 156 frontend tests, production build, three Chrome exercises, two replays, 120 measured returns, account isolation, external edits and read-only retry.
* [x] **Application and Verification** From `6fea6d3`, [separate Session and Run reads from media discovery](ReviewVerification.md#session-reads-and-media-discovery). Verified 139 Python tests, Chrome camera recovery, mixed and offline media, two replays and six paired catalogue profiles.
* [x] **Workspace and Verification** From `8b4ad0a`, [keep the returned Run in view after a late vehicle summary](ReviewVerification.md#return-after-a-late-vehicle-summary). Verified 156 frontend tests, production build, three Chrome exercises, both replays, read-only transitions, keyboard and scroll controls at desktop and narrow widths.
* [x] **Application and Verification** From `e474c99`, [stop waiting for messages after automatic calibration finishes](ReviewVerification.md#automatic-calibration-cancellation). Verified 160 Python tests, 3,500 invalid reference requests, decoder release on disconnect, two linked recordings and bilingual browser cancellation and retry.
* [x] **Application and Verification** From `983fdf5`, [resolve each Run recording once per report request](ReviewVerification.md#linked-report-open). Verified 211 Python tests, three paired library profiles, two replays, bilingual browser recovery, offline media, removal during projection, Windows case changes and legacy snapshots.
* [x] **Domain and Application** From `9e1608f`, [separate report identity from activity ownership](ReviewVerification.md#report-identity). Verified 338 Python tests, 156 frontend tests, production build, three Chrome exercises, two recording replays and exports, misplaced reports, legacy snapshots and both OpenAPI documents.
* [x] **Workspace and Verification** From `3436878`, [verify the job and source together](ReviewVerification.md#tracking-job-identity) at submission, recovery and every status update. Verified 157 frontend tests, production build, three Chrome exercises, bilingual mismatch and retry, real CPU cancellation and completion, and two recording replays.
* [x] **Workspace and Verification** From `3436878`, [check the selected Session, Run and link](ReviewVerification.md#tracking-job-identity) across editor switches, retry and job recovery. Verified shared media, two cameras, timing-only review, focus restoration and separate dashboard totals.
* [x] **Application and Verification** From `5186a9e`, [replace active Session documents with relational Run ownership](ReviewVerification.md#relational-run-ownership). Start a new library without converting old data. Verified parent keys, Trash and restoration, timing visibility, background publication, two replays and exports, three Chrome exercises and three Session sizes.
* [x] **Application and Workspace** From `348eec8`, [review recorded Runs without the original video](ReviewVerification.md#saved-recording-reports). Verified separate timing and recording totals, calibration and camera motion, ownership, retry and keyboard return, three Chrome exercises and two recordings with and without media.
* [x] **Workspace and Application** From `54d10e1`, [bind editing, calibration and report refresh to the selected Session, Run and link](ReviewVerification.md#editor-source-ownership). Verified switching, retry, CPU tracking, three Chrome exercises and two recording replays. Tracking and calibration now own their requests outside `Workspace.tsx`.
* [x] **Application and Verification** From `c71c42c`, [reuse measured reports](ReviewVerification.md#reopening-a-measured-report) only while the source, inputs and generated files still match. Verified edits, repair, concurrent renames, Chrome and two recordings. Windows Application Control blocked the independent installer upgrade check.
* [x] **Workspace and Verification** From `17f07ee`, [index only the samples in the selected clip](ReviewVerification.md#short-clip-on-a-long-recording). Verified source frame numbers, gaps, G traces, lap selection, two recordings, 169 frontend tests, the production build and three Chrome exercises. Individual seeks cost more in the dense benchmark.
* [x] **Workspace and Verification** From `0651835`, [centralize editor navigation and calibration return](ReviewVerification.md#editor-navigation-and-return). Verified isolated drafts for two Runs, correction ranges, seeks, keyboard focus, delayed maps, cancel and save, 175 frontend tests, the production build, three Chrome exercises and two recordings.
* [x] **Workspace and Verification** From `b394727`, [tie detector suggestions to the active selection frame](ReviewVerification.md#selection-frame-and-scan-results). Verified moving the start, manual handoff, delayed device checks, redraw, two picks per scan, 181 frontend tests, production build, three Chrome exercises and two recording replays using saved boxes.
* [x] **Workspace and Verification** From `3bc0f06`, [separate draft boxes and report focus](ReviewVerification.md#draft-boxes-and-report-focus). Verified corrections, rename, removal, manual restore and job completion with 228 Python tests, 185 frontend tests, the production build, three Chrome exercises and two recordings.
* [x] **Workspace and Verification** From `15f221b`, [bind sparse replay to absolute frames](ReviewVerification.md#sparse-replay). Verified 188 frontend tests, production build, three Chrome exercises, 5,398 car and frame pairs across two recordings, and 36 unchanged report replay hashes. Reran the frontend tests, build, sparse Chrome exercise and both recordings after aligning the camera label with the frame table.
* [x] **Application and Workspace** From `5b3cd02`, [reject stale track edits and delayed jobs](ReviewVerification.md#concurrent-report-edits). Verified 389 selected Python tests, 191 frontend tests, production build, three Chrome exercises, two windows, two links to the same clip and two recording replays. The first dashboard exercise timed out during the simulated camera stop. After `7008d55` the final test groups passed separately.
* [x] **Application and Workspace** From `af94b77`, [protect concurrent changes to calibration, limits, lens and finish lines](ReviewVerification.md#concurrent-setup-edits). Verified 692 Python tests in the full run, 26 focused checks including a new tile fit case, 195 frontend tests, production build, three Chrome exercises and two recording replays.
* [x] **Application and Workspace** From `7c5d643`, [keep setup and measurements together](ReviewVerification.md#consistent-report-reads). Verified 232 selected Python tests, 198 frontend tests, production build, three Chrome exercises and both recordings. Covered initial retry, concurrent finish changes, first limits, job completion and offline review.
* [x] **Application and Verification** From `7c5d643`, integrated after `f1f75c9`, [reuse saved geometry for finish and limits edits](ReviewVerification.md#offline-geometry-after-setup-edits). Verified 198 frontend tests, production build and three Chrome exercises. After tightening the queued-reader guard, reran 136 selected Python tests, the Chrome editor and six offline edits across both recordings.
* [x] **Application and Workspace** From `ccf4fca`, [keep the reviewed driving boundary through job publication](ReviewVerification.md#recorded-job-boundaries). Verified 327 selected Python tests, 198 frontend tests, production build, three Chrome exercises and six CPU checks across two recordings. The first Chrome run exposed an automatic scan behind the conflict alert. All groups passed after disabling that scan.
* [x] **Application and Workspace** From `d091430`, [bind Find cars to the displayed setup through selection](ReviewVerification.md#scan-and-selection-ownership). Verified 374 selected Python tests, 199 frontend tests, the production build, all three Chrome exercises and both recording probes. The first editor run timed out while the build was being replaced. All three exercises passed together on the final build.
* [x] **Workspace** From `390399e`, [share analysis readiness across Cars and Frame data](ReviewVerification.md#analysis-readiness). Verified 200 frontend tests, production build and three Chrome exercises. Checked manual selection, two draft resets with one write, optional failure on both recordings and the Chinese controls.
* [x] **Workspace and Verification** From `d1ca9b0`, [share telemetry and simplify gap navigation](ReviewVerification.md#telemetry-and-frame-navigation). Production code shrank by 31 lines. Verified 203 frontend tests, production build, three Chrome exercises, both recordings in desktop and portable views, the two-lap fixture and the 180,000-frame stress case.
* [x] **Workspace and Verification** From `10dc5b6`, [share fastest-lap selection and crossing times](ReviewVerification.md#fastest-lap-and-comparison-selection). Production code shrank by 38 lines. Verified 205 frontend tests, production build, three Chrome exercises, two recordings in the editor and portable exports, shared crossings, ties and six-car comparisons. B still lacks a reliable reference for the comparison plot.
* [x] **Workspace and Verification** From `c9a87b5`, [share the editor feedback lifecycle and dialog busy state](ReviewVerification.md#workspace-feedback). Production code shrank by 39 lines. Verified 205 frontend tests, production build, three Chrome exercises and both recordings. B passed separately after increasing the preview readiness wait.
* [x] **Workspace and Verification** From `c905d10`, [share calibration dialog saves and protect the tile draft on Escape](ReviewVerification.md#calibration-editor-dialogs). Production code shrank by 31 lines. Maximum conditional nesting stayed at three. Verified 205 frontend tests, production build, three Chrome exercises, both recordings, pending writes, retry, scan locks and stroke cancellation.
* [x] **Workspace and Verification** From `9f16cbb`, [share point dragging and protect unsaved track boundaries](ReviewVerification.md#track-boundary-dragging). Production code shrank by eight lines. Verified 205 frontend tests, five backend mask tests, production build, three Chrome exercises, both recordings, mixed keyboard input, lost capture and emulated touch.
* [x] **Workspace and Verification** From `7f61efc`, share boundary checks across drawing and dragging, keep the last valid outline, and restore keyboard focus when removing exclusions. Verified 211 frontend tests, production build, Chrome exercises (including Chinese and keyboard undo), and both recording replays with saved observations. A and B matched the baseline geometry and each issued one calibration write. Revert client and test changes together.

**Coordinator** owns this list. A checked box means verified in the integrated tree. Record the relevant commit, test and remaining caveat under Evidence. The working plan is [Sessions and Runs](SessionPlan.md). The [Digital Track design](DigitalTrack.md) separates catalogue work from mapping experiments.

## Review follow-up

* [x] **Preview reconnect** From `02d3e1d`, reuse_engineer separated receiver cleanup and retry decisions and shared the preview guard. test_verifier reproduced [stale recording, marking and detection](../tests/test_windows_camera.py) and checked the fix. ui_reviewer identified an uncertain recording handoff. Coordinator separated camera tools and integrated [browser checks](../frontend/tests/previewReconnect.browser.mjs) for both response orders and lost acknowledgements. [Two Windows input replays](LiveRun.md#manual-preview-reconnect) preserved the clock boundary and committed evidence. `python dev.py changed` passed 132 Python tests, 141 Node tests, the build and both Chrome exercises. Seven live track tests passed separately. Real devices remain unverified. Keep the new client and server together on rollout or rollback.

* [x] P0.9e from `65031ef` — [Bound photo retention](IdentityStorage.md#photo-archive-limit) without eviction. reuse_engineer added transactional limits, test_verifier checked concurrent writers and rollback, ui_reviewer checked the shared controls, Coordinator integrated the editor, live notices and common catalogue checks. [Archive tests](../tests/test_photo_archive.py) and [Chrome](../frontend/tests/vehicleLibrary.browser.mjs) cover full archives and restoring unlimited capture. Both recordings preserved their measurements and video with caps of 3 and 0. `dev.py changed` passed 461 of 462 Python tests. Windows Application Control blocked the temporary upgrade executable with WinError 4551. The final 35 targeted Python tests including the additional rollback test, 140 Node tests, production build and both Chrome exercises passed. Older writers ignore the limit.

* [x] P0.9d from `8175a1c` — [Record the winning crop and label source](IdentityStorage.md#photo-provenance). reuse_engineer paired capture metadata with queued images, test_verifier checked [track changes and undo](../tests/test_photo_sources.py), ui_reviewer checked terminology and keyboard interaction, Coordinator integrated provenance and [Chrome verification](../frontend/tests/vehicleLibrary.browser.mjs). Both recording controls kept all 41 JPEGs and original measurements. A four-process downgrade and return preserved history. `dev.py changed` passed 456 of 457 Python tests, 140 Node tests and the build. Windows Application Control blocked the temporary upgrade test executable with WinError 4551. Both Chrome exercises passed separately. P0.9 remains open for archive retention beyond the training window.

* [x] P0.9c from `47d250d` — [Delete one saved crop](IdentityStorage.md#saved-photo-deletion) and show training status. reuse_engineer implemented storage and feedback guards, test_verifier verified [transactions](../tests/test_vehicle_photos.py) and concurrent edits, ui_reviewer checked confirmation and stale selection, Coordinator integrated the [browser workflow](../frontend/tests/vehicleLibrary.browser.mjs). Both recordings kept all measurements in temporary libraries. Older readers can regenerate a preview from retained video. `dev.py changed` passed 450 of 451 Python tests, 140 Node tests and the build. Windows Application Control blocked the temporary installer test with WinError 4551 on both runs. Both Chrome exercises passed separately. P0.9 remains open for capture and descriptor provenance.

* [x] Coordinator, from `f980910`, isolate [body shell revisions](IdentityStorage.md#body-shell-revisions) by capture order. [API tests](../tests/test_vehicle_shells.py) cover old and new evidence, concurrent revisions, scope and reassignment. [Chrome](../frontend/tests/vehicleLibrary.browser.mjs) checks Enter, Escape, explicit confirmation, historical photos and undo in both languages. `dev.py changed` passed 446 Python tests, 139 Node tests, the build and both Chrome exercises. Also reran 13 plan and release tests. A separate Chrome run checked competing saves and another simulated an older API. Both recordings preserved all original positions and laps, with zero laps on B. Replaying the same inputs checks isolation only. Revert client and server together. Older programs can reuse old shell evidence. P0.9 remains open for provenance and crop deletion.

* [x] Coordinator, from `1b67582`, separate cross-Session photo use from manual assignment. [Scope and rollback](IdentityStorage.md#photo-scope-for-named-vehicles) cover legacy readers, which ignore the restriction. [API tests](../tests/test_vehicle_library.py) verify old catalogues, partial writes, competing edits, suggestions and training limits. [Chrome](../frontend/tests/vehicleLibrary.browser.mjs) checks cancel, stale edits, refresh and changing scope at 360 px. Both [recording controls](ReviewVerification.md#recording-checks) kept all boxes, Stints and laps. A second Session saw 0, 2 and 0 examples with sharing off, on and off again for each test car. Manual assignment and undo worked throughout. `dev.py changed` passed 104 Python and 138 Node tests, the build and both Chrome exercises. The two release checks also passed. P0.9 remains open for shell revisions, provenance and deletion.

* [x] Coordinator, from `41cd638`, integrate [confirmed photo pairs](IdentityStorage.md#confirmed-photo-pairs). [API regressions](../tests/test_vehicle_library.py) and [Chrome](../frontend/tests/runActivities.mjs) verify consent, undo, a simulated timeout response and both languages at 360 px. A separate Chrome run used three crops from A to confirm, assign, withdraw, undo and reload. `dev.py changed` passed 26 Python tests, 138 Node tests, the build and both browser exercises. Another 76 practice, storage, export, analysis and lap tests passed. Both recording controls retained baseline boxes, Stints and laps. B had zero laps. This measures reversible examples only. Revert this commit to remove the counters and query.

* [x] Coordinator, from `e2f1124`, share [report refresh](../frontend/src/calibration/useReportRefresh.ts) after calibration changes. [Manual limits](../frontend/tests/manualLimits.browser.mjs) reproduced a missing read after clearing an outline. [Chrome](../frontend/tests/limits.browser.mjs) now checks recovery after a failed read, no duplicate writes, the finish line, settings during retry and both languages at 360 px. An extra local Chrome run removed a simulated lens, preserved pending corners and retried twice without another upload or metadata read. No camera was calibrated. `dev.py changed` passed 138 Node tests, the production build and both Chrome exercises. Both [recording controls](ReviewVerification.md) matched baseline boxes, stints and laps and undid reassignment. B had no laps. Revert this frontend commit independently.

* [x] Coordinator, from `bdafbdb`, share a pending limits check across opens of the same recording and calibration. [API tests](../tests/test_studio_api.py) cover a shared result or miss, superseding saves, exceptions and retry. [Chrome](../frontend/tests/runDesk.mjs) also covers a check completing between the initial read and POST. The new editor picks up the outline with one extra read after a skipped check. A separate local Chrome run paused the detector, reopened the Run and confirmed two POSTs shared one detection. `dev.py changed` passed 153 Python tests, 137 Node tests, the production build and both Chrome exercises. Sharing is limited to one server process. Revert this commit to restore the previous behavior.

* [x] Coordinator, from `185d8a1`, isolate automatic limits for older recordings. [API checks](../tests/test_studio_api.py) cover concurrent saves, projection changes and duplicate checks. [Draft tests](../frontend/tests/setup.test.mjs) preserve edits across a first limits check. [Chrome](../frontend/tests/runDesk.mjs) reproduced lost corners and now checks Reset and renaming during refresh. `dev.py changed` passed 151 Python tests, 136 Node tests, the build and both Chrome exercises. Both [recording controls](ReviewVerification.md) matched baseline boxes, stints and laps including zero laps on B. Undo passed on both. Reopening during another active check can delay the new outline until the next open. Detection is coordinated within one server process. Revert this client and server commit together.

* [x] Coordinator, from `06ddc67`, bound presets, time edits and keyboard shortcuts to the linked Run. [Range tests](../frontend/tests/range.test.mjs) cover nonzero starts, fractional rates and one-sided limits. [Chrome](../frontend/tests/runActivities.mjs) reproduced an enabled start button at F99 outside F100–F200. It now checks both languages, absolute frame entry and the full preview from F100 through F200 with looping off. `dev.py changed` passed 133 Node tests, the production build and both Chrome exercises. Long Run presets were checked with synthetic ranges. Revert this frontend commit to roll back.

* [x] Coordinator, integrate the three-agent trial from `debb023`. Five new [draft tests](../frontend/tests/setup.test.mjs) failed on `26a3cfb` and passed with shared range and selection rules. [Chrome](../frontend/tests/runDesk.mjs) verified cancel and confirm after removing the last car using a single simulated missing observation. Server data stayed intact. `dev.py changed` passed 426 Python tests during the trial, then 126 frontend tests, the build and both Chrome exercises on the final frontend. This checks editing behavior only. Revert this change independently of the agent definitions.

* [x] Coordinator, from `179ef4e`, add [tracking_researcher and systems_optimizer](../AGENTS.md#project-agents). Parsed all five role files, checked their links and verified that `codex debug prompt-input` includes the project instructions. Ran the new roles as named agents in separate worktrees. Their [first investigation](IdentityStorage.md#research-and-diagnosis-of-a-staggered-return) isolated an expired prediction still blocking car 5. `python dev.py changed` passed 531 Python tests, 144 frontend tests, TypeScript and the build. Revert the role definitions and guidance together to roll back.

* [x] Coordinator, from `26a3cfb`, define [the original three project roles](../AGENTS.md#project-agents). Validated all three TOML files and checked the project instructions with `codex debug prompt-input`. Three named agents in separate worktrees reviewed, reproduced and fixed a draft regression. Native role selection varies by client. The handoff uses explicit task names when necessary. Revert the role definitions and instructions together to roll back.

* [x] Codex, from `6b72e4b`, remove the unused engine panel, its CSS and an unused lap formatter. Both app entry points were checked and the bundled offline JS and CSS were byte-identical. [Engine tests](../frontend/tests/engine.test.mjs) cover missing hardware and the return of the preferred device. `dev.py changed` passed 121 Node tests and the stricter TypeScript and production build. No physical GPU swap was tested. Revert this commit to restore the previous checks and panel.

* [x] Codex, from `9744f03`, simplify selection, desk routing and [tracking requests](../frontend/tests/trackingRequest.test.mjs). [Chrome](../frontend/tests/runActivities.mjs) places six boxes, advances one frame and checks the limit message and disabled action. `dev.py changed` passed 120 Node tests, the build and both Chrome exercises. The [two recording controls](ReviewVerification.md) matched baseline boxes, stints and laps, and both undid reassignment. Recording B had no laps. These checks do not measure identification accuracy. Revert this frontend change independently.

* [x] Codex, from `17edb44`, share calibration mark rules and separate guided and manual setup. [Mark tests](../frontend/tests/marks.test.mjs) check frame selection and retained tiles across finish edits. [Chrome](../frontend/tests/runActivities.mjs) switches from manual scale to finish and back after a gridless import. `dev.py changed` passed 114 Node tests, the build and both Chrome exercises. Physical camera calibration remains untested. Revert this frontend commit to restore the previous editor.

* [x] Codex, from `8ec58dd`, share tracking preferences and load the recording editor on demand. [Chrome](../frontend/tests/runActivities.mjs) reproduced stale appearance settings on return to Sessions and now checks that switch, modal drops and the manual fallback on four gridless imports. `dev.py changed` passed 111 Node tests, the production build and both Chrome exercises. Vite reported 351.22 kB for the entry script, previously 505.65 kB. The editor still loads on first use. Revert this commit for the earlier loading behavior.

* [x] Codex, from `1fc764b`, separate Session navigation, overview and Run actions. Search now indexes events once per event list and skips revision lookup on unpinned Sessions. [Search tests](../frontend/tests/activity.test.mjs) and [Chrome](../frontend/tests/runActivities.mjs) cover missing events, name changes, no matches, Session selection, imports, Trash and simulated capture. `dev.py changed` passed 111 Node tests, the build and both Chrome exercises. Revert this frontend commit independently. Large catalogues still render all matching Sessions.

* [x] Codex, from `8ee76bc`, share video selection and upload validation. [Chrome](../frontend/tests/runActivities.mjs) reproduced a background drop starting an import during Run editing. After the fix, the draft stays intact and the explicit pickers and link uploads work. `dev.py changed` passed 110 Node tests, the build and both browser exercises. Lens file selection shares the picker but requires a separate physical calibration check. Revert this change alone to roll back the frontend.

* [x] Codex, simplify the vehicle library and live capture from `1d6e1f8`. Split vehicle edits and rendering in `f488d55`, separate capture and preview in `891eadb`, and share camera guards and batch preparation. See [verification, scope and rollback](ReviewVerification.md#live-workflow-refactor).

* [x] Codex, stage 1 from `12492e7` to `02a3de6`. Resolve timing, manual car continuity, review and training undo, projection isolation, clip recovery and the Chrome storage contract. See [boundary regressions](../tests/test_review_boundaries.py), [identity tests](../tests/test_vehicle_library.py) and [Chrome](../frontend/tests/runActivities.mjs). The targeted suite passed 105 tests, followed by 18 checks including the new retry and CSV cases. Chrome passed playback, data-only, photo, drag, undo and reload checks with a simulated camera input.
* [x] Codex, stage 2 from `02a3de6`. Share tracking, media, visible identities and capture admission. Defer the library and car selectors until opened. See [verification and replay limits](ReviewVerification.md). For rollback stop capture, copy the library while closed and revert these stages in reverse order. Keep the database and original clips. Older clients cannot restore review and training snapshots.

## Assisted track recognition

Coordinator owns [D3 and D4](DigitalTrack.md) from `2df2d8c`. Keep tuning and evaluation data separate.

* [x] D3 · Seven frozen geometry cases and an external camera pair with eight independent visual labels. See the [benchmark](DigitalTrack.md#frozen-evaluation).
* [x] D4a · Retrieve metric layout candidates and report ambiguous or conflicting evidence.
* [x] D4b · Estimate rigid poses, check spatial support and reject stale inputs.
* [x] D4c · Preview, explicitly confirm or decline and preserve existing manual workflows.
Evidence from `3005e73`, `941ba12` and `2cac68e` includes the geometry controls, 52 focused Python tests, browser review and two calibrated views. See the [Windows release](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.17) for package and recording results. Roll back to manual alignment and retain the additive tables.

* [ ] Expand D3 with surveyed views at other venues before enabling automatic decisions.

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

* [x] **Workspace · ReID feedback** Codex implemented reversible supervised learning from `076c095`.
  * [Evaluation and rollback](#vehicle-library-feedback) and [tests](../tests/test_vehicle_library.py). The final focused run passed 81 tests, 100 frontend tests and the production build. During `python dev.py changed`, 409 of 410 Python tests passed. Windows Application Control blocked the temporary upgrade test executable with WinError 4551, also on an isolated retry. Installer verification remains open.

* [x] **Workspace · Identity library** Codex implemented photo-based manual assignment and lap grouping from `90809ef`.
  * [Usage](Practice.md#automatic-practice-timing) and [regression tests](../tests/test_vehicle_library.py). The desktop library keeps one optional crop per Stint. Manual moves preserve lap measurements and reject overlapping, active or stale assignments atomically. Named cars can be selected across Sessions.
  * Local verification on Windows included `python dev.py changed` (409 Python and 100 frontend tests), followed by 10 focused storage/library tests including legacy clips, 100 frontend tests and a production build. A Chrome desktop API check covered single and multi-photo drops, undo, click assignment, rename and reload. On 900 frames of `4wj4kQbuIjo`, the test grouped 11 Stints into nine identities and retained 16 laps. On 1,800 decoded frames of `bsX6aDoGSkA`, 30 Stints had photos and a two-Stint move persisted. No completed laps were detected there. These are workflow checks without identity ground truth.
  * Limits include motion blur, missing images in data-only history and one-step in-page undo. The library covers automatic timing. It cannot split a mixed Stint or restore a missed crossing. To roll back, reverse unwanted assignments in Practice history and revert this feature commit. Existing timing and assignment records remain readable. Older builds ignore the additional tables.

Coordinator owns the [continuous learning plan](IdentityStorage.md#continuous-learning-plan) from `7705bdd`.

* [x] **Domain · P0.5e** Carry bounded trusted views across observation tracks within one Stint.
* [x] **Application · P0.5f** Delay disputed matches, require consistent evidence and prevent contamination after gaps.
* [x] **Storage · P0.9** [Scoped photo recognition](IdentityStorage.md#photo-scope-for-named-vehicles), [shell revisions](IdentityStorage.md#body-shell-revisions), [photo provenance](IdentityStorage.md#photo-provenance), [deletion](IdentityStorage.md#saved-photo-deletion) and [archive limits](IdentityStorage.md#photo-archive-limit) preserve manual assignments and timing history. Independent recognition accuracy remains a P2 evaluation.
* [x] **Identity · P1** Derive [reversible examples](IdentityStorage.md#confirmed-photo-pairs) from confirmed corrections.
* [ ] **Engine · P2** Codex recorded the [existing encoder baseline](#per-recording-reid-reuse) from `9962c34`. Benchmark a dedicated encoder with independent labels.
* [ ] **Verification · P3** Gate model promotion and exercise rollback.

Coordinator owns the work on `feature/continuous-timing` from `dd02e5f`. P0.5c uses `565a766` as its baseline. See the [identity and storage plan](IdentityStorage.md). Finish this before the dedicated board.

* [x] **Domain · P0.5a** Reconnect a unique returning observation track to its open Stint. Reject ambiguous and overlapping candidates.
* [x] **Application · P0.5b** Persist vehicle, Session entry and observation track identities. Preserve corrections and old libraries.
* [x] **Storage · P0.6** Queue position batches with bounded capacity, ordered durable event barriers and explicit failure handling.
* [x] **Verification** Compare ordinary and interrupted footage, old exports, simulated failures and the automated suite.
* [x] **Domain · P0.5c** Resolve the four Hong Kong return failures. Inspect nearby competitors, separate possible takeovers from splits and verify additional close passes.
* [x] **Domain · P0.5d** Starting from `62efe0c`, distinguish concurrent returns with similar paint. Preserve review for weak evidence.
* [ ] **Verification · Dense traffic** Codex recorded [long-gap ReID](#long-gaps-with-low-saturation-liveries) from `d2affa4` and [two short-gap replays](#fast-returns-after-short-simultaneous-losses) from `aefd826`. Review the six short simultaneous losses and confirmation delays. Label surrounding cars and verify similar liveries on a separate recording.
  * [x] From `39c9fa6`, reuse_engineer shared livery checks across short and long returns, test_verifier reproduced stale takeovers and ui_reviewer checked selection and clocks. Coordinator fixed a red/green swap after a merged box and verified [three recordings](IdentityStorage.md#short-returns-and-close-passes). `python dev.py changed` passed 108 tests.
  * [x] From `2e20d6a`, Coordinator labelled [the pole beside car 5](IdentityStorage.md#a-marshals-pole-beside-car-5). Reuse protected the existing track, Verification reproduced false laps and UI checked hand selection. The 37 wrong observations during the mask fell to zero. The returning car still needs review. `python dev.py changed` passed 110 tests.
  * [x] From `f8cc780`, reuse_engineer isolated the [initial motion check](IdentityStorage.md#motion-before-timing), test_verifier exercised noise and rapid stops, and ui_reviewer checked both timing modes. Coordinator confirmed two false Stints disappeared with eight laps intact. Full traffic recovered both cars in 1/6 masks and the single returning car in 7/12. `python dev.py changed` passed 112 tests.
  * [x] From `179ef4e` with unchanged production code at `014c8f5`, Research and Systems isolated the [staggered return](IdentityStorage.md#measured-outcome). Reuse updated prediction expiry, Verification tested both galleries and UI checked selection and clocks. The coordinator confirmed 5 returned at frame 665 with the original Stint and a 10.120 s lap. `python dev.py changed` passed 114 tests.
  * [x] **Domain and Verification** From `2321eb3`, share appearance voting and test [the last of three similar cars](IdentityStorage.md#last-return-among-three-similar-liveries) against two visible rivals. Both synthetic positives recovered. Eight ambiguous controls stayed under review. All 53 cached replays matched and `python dev.py changed` passed 121 tests. Real three-car recovery still needs labelled footage.
  * [x] **Systems and Verification** From `1c6b9ae`, allow [a final paired vote](IdentityStorage.md#a-final-paired-vote) without dropping a measured lap. Both new recoveries took 83 ms extra. All four interrupted or late controls stayed separate. Two raw recordings matched, 50 of 53 cached replays were unchanged and `python dev.py changed` passed 132 tests.
  * [x] **Systems and Domain** From `622f261`, verify [a previously unseen lane](IdentityStorage.md#a-short-return-on-an-unseen-segment) with two independent passes. The 600 mask recovered at 793 with four lap times intact. The other 52 fixed replays matched and `python dev.py changed` passed 126 tests.
  * [x] **Verification and Domain** From `69b2f07`, check [the green-and-white pair in A](IdentityStorage.md#two-pale-cars-near-a-stale-prediction). In 94 masked replays the cars no longer took each other's numbers at scored reference points. All lap times matched. Both raw recordings and 140 affected tests passed.
  * [x] **Domain and Verification** From `aa74066`, verify [the Hong Kong 300 mask](IdentityStorage.md#a-staggered-return-with-few-isolated-views) with independent source labels and a separate gallery for cars returning at different times. Both numbers recovered in 6/6 fixed pairs and 7/14 shifted pairs. The 12 single returns stayed at 7/12. Both raw controls matched, 168 lap times were preserved and `python dev.py changed` passed 146 tests.
  * [x] **Coordinator and Verification** From `7bbffd2`, [keep the gantry crossings with their cars](IdentityStorage.md#gantry-crossings-before-confirmation). The white car starts at frame 89.44 and the red-and-white car at 99.09. Short masks held at 6/6 joint and 7/12 single. Long masks improved from 2/6 to 5/6 joint and 3/12 to 11/12 single. Both raw recordings and 155 affected tests passed.
  * [x] **Systems and Verification** From `d27b079`, [separate dark and light blue at the merge](IdentityStorage.md#a-dark-car-and-a-light-blue-car-share-a-box). The false 10.991 s lap is gone. Pink and white recovers 9.706 s and yellow and white retains 10.102 s. Checked both raw recordings, 53 fixed and 42 shifted replays, manual selection, undo and reopening. All 171 affected tests passed.
  * [x] **Domain and Verification** From `2286802`, [keep 20 on orange as white separates](IdentityStorage.md#orange-and-white-separate-in-recording-b). Both detection orders retained ten earlier observations and ended 20 at 1238. Both recordings, 53 fixed and 42 shifted replays, 14 additional masks, undo and reopening checked. All 166 affected tests passed. Six missing frames still prevent recovery.
  * [x] **Domain and Verification** From `cd41a80`, [stabilise detection priority](IdentityStorage.md#stable-detection-order). Both raw recordings matched in three orders. B kept 30 Stints. All 95 controls and 171 affected tests passed.
  * [x] **Domain and Verification** From `97a0448`, [recover the twin lights after the hidden bend](IdentityStorage.md#twin-lights-after-the-hidden-bend). Automatic 17 skipped the pink tail and returned at 1233. Both raw recordings, 95 controls, 36 additional masks and 177 affected tests checked. Four longer masks remain open below.
  * [x] **Domain and Verification** From `e612e51`, [recover 17 beside the pink tail](IdentityStorage.md#split-beside-the-pink-tail). All four masks ending at 1262–1265 recovered at 1273. The other 29 cars matched. Checked both raw recordings, a masked raw replay, 95 controls, 47 masks and 178 affected tests.
  * [x] **Domain and Verification** From `dfa5ccc`, [protect the stopped white car during a pass](IdentityStorage.md#passing-a-stopped-car). All three long masks went from 77 wrong observations to zero during the pass. Verified 48 manual cases, eight extra missing intervals, both raw recordings, a masked raw replay, 95 controls, 47 masks and 182 affected tests.
  * [x] **Domain and Verification** From `dd0005f`, [keep a slot available at the exit](IdentityStorage.md#a-full-field-at-the-exit). Three long masks in B retained the pending clock and restored 30 Stints. Cars 23 and 30 matched the control in nine replays. Both raw recordings, one masked recording, 95 controls, 47 masks, eight extra gaps and 196 affected tests passed.
  * [x] **Domain and Verification** From `ebec39b`, [handle two arrivals just before expiry](IdentityStorage.md#two-arrivals-before-expiry). Car 26 regained its first frame. All 29 other cars matched the control when 17 was masked through 1274–1276. Verified both raw recordings, one masked raw replay, 95 controls, 47 masks, eight extra gaps, nine order checks and 191 affected tests.
  * [x] **Domain and Verification** From `9d7af08`, [recover 17 after the normal deadline](IdentityStorage.md#late-return-with-a-known-approach) in B with masks ending at 1274–1276. Recovered 271 measured positions at 1284 with review intact and matched the other 29 cars. Verified both raw recordings, one masked raw replay, 95 controls, 58 mask endpoints, eight extra gaps, nine order checks, ten timing boundaries and 202 affected tests.
  * [x] **Domain and Verification** From `0941a90`, [keep each click with its car](IdentityStorage.md#keeping-a-click-with-its-car). Orange stopped taking 218 positions from the twin lights. The lights recovered at 1233 and white skipped the pink tail. Verified both raw recordings in both modes, 95 controls, a masked replay, 47 masks, eight extra gaps and 205 affected tests.
  * [x] **Domain and Verification** From `cfb31f9`, [protect 23 after the white car leaves the frame](IdentityStorage.md#a-fast-white-car-leaves-the-frame). Removed 18 red-car measurements from the replay without changing the other 29 cars. Verified both original recordings in both modes, 95 controls, 55 masked replays, 26 early exits, 101 additional occlusions and 199 affected tests.
  * [x] **Domain and Verification** From `eb10f18`, [share the neutral colour check](IdentityStorage.md#shared-neutral-colour-checks) across appearance and motion matching. Verified both original recordings in both modes, 95 cached controls and 199 affected tests.
  * [x] **Domain and Verification** From `fa4a622`, [keep reflections and split bodywork off the clock for 23](IdentityStorage.md#a-pale-car-disappears-before-the-straight). Matching returns rose from 10 to 29 in 101 windows and from 7 to 21 in 84 shifted windows. Verified both recordings in both modes, a masked raw replay, 95 controls and 200 affected tests.
  * [x] **Domain and Verification** From `13e314c`, [separate a follower at the same exit](IdentityStorage.md#a-second-car-reaches-the-same-exit). Removed 27 incorrect observations of 17 and traced the remaining ten to a new Stint. Verified 101 windows, 140 exit trials, both recordings in both modes, a masked raw replay, 95 controls, 42 additional gaps and 201 affected tests.
  * [x] **Domain and Verification** From `9897ac7`, [separate scoring, conflict resolution and admission](ReviewVerification.md#attendance-update). Verified 202 affected tests, 44 direct comparisons, both recordings in both modes, one masked raw replay, 95 controls and 101 occlusion windows.
  * [x] **Workspace and Verification** From `9897ac7`, [share frame selection and box placement](ReviewVerification.md#frame-selection). Verified 148 frontend tests, a production build and all three Chrome exercises with FFmpeg 9.0.2.
  * [x] **Workspace and Verification** From `4be7c20`, [preserve the final frame duration](ReviewVerification.md#preview-frame-duration). Verified 123 affected Python tests and three Chrome workflows with FFmpeg 7.1, 11 video tests with 9.0.2 and both recordings on both encoders.
  * [ ] **Dense traffic** Prevent the parked 23 from taking 17 when masking starts at 1479 before the combined detection at 1482.
  * [x] **Dense traffic** [Tested prior paths and a stationary lookalike](IdentityStorage.md#when-a-stopped-car-looks-like-a-return). Rejected automatic joining after 25 false assignments in 39 controlled trials. The five split Stints remain available for review.
  * [ ] **Workspace** Show when a car is out of view on the ordinary camera board as well as the focused board. Keep identity review distinct from loss of observation.
  * [ ] **Dense traffic** When 17 is masked through 1283–1287, investigate later independent evidence for reassociation or manual review. Preserve the selection deadline and other cars. Avoid extending the motion prediction.
  * [ ] **Workspace** Keep the same short number for a visible selection token when other cars enter or leave the camera panel, overlay and live metrics.
  * [x] **Selection and Verification** From `986d24b`, [keep a click through a brief merge](IdentityStorage.md#clicking-just-before-a-merge). White selected at 1052 started at 1056 with 155 measurements. Checked both raw recordings, concurrent orange and pink clicks, 27 order checks, 72 stopped-car replays and 184 affected tests.
  * [ ] **Workspace** Tell drivers when a pending selection expires during a merge and offer a fresh selection without transferring consent.
  * [ ] **Workspace** Keep each car's colour stable when another row leaves the live board. Check repeated reordering, correction and undo.
  * [x] **Domain and Verification** From `af7580a`, [recover single pale returns](IdentityStorage.md#one-pale-car-returns). All three regressions of 4 and all four single masks at 530 recovered. The 218 masked trials had no scored 4/5 swaps or changes to lap times. Five early stops preserved the pending segment for review. Both raw recordings, 53 controls and 147 affected tests passed.
  * [x] **Workspace and Verification** From `70fbd5c`, [show how many cars are awaiting identification](IdentityStorage.md#returns-awaiting-identification) without publishing provisional numbers. Verify both languages, selection, recovery and review. The 53 replay controls retained all 168 laps. Fourteen cutoffs preserved additional pending Stints. Both raw recordings, 159 Python and 145 frontend tests passed.
  * [x] **Domain and Verification** From `98ad3c7`, guard [nearby returns beside a resumed rival](IdentityStorage.md#nearby-returns-beside-a-resumed-rival) at direct tracking and confirmed reassociation. Missing first votes, ties and short histories now preserve review. Both recordings and 52 cached cases matched. One sustained absence prevented 114 wrong observations under 1. `python dev.py changed` passed 128 tests. Three-car automatic recovery remains part of the dense traffic investigation.
* [x] **Storage · P0.7** Benchmark migration, concurrent reads, online copies and recovery with synthetic histories from `f2e3f7f`.
* [ ] **Verification · P0.8** Test hardware exhaustion and recovery with sustained camera input. Correlate commit delays with frame gaps and writer backlog.
  * [x] **P0.8a** From `7ad6fe0`, reuse_engineer instrumented the [writer](../tests/pressure_trace.py), test_verifier checked [backpressure and rollback](../tests/test_pressure_trace.py), ui_reviewer reviewed measurement limits and Coordinator integrated the [two recording controls](IdentityStorage.md#capture-under-storage-pressure). Both timed out at the long lock and recovered exactly the committed prefix. `dev.py changed` passed 467 of 468 Python tests, 140 Node tests and the build. Windows Application Control blocked the upgrade test with WinError 4551. The final focused run passed 71 Python tests.
  * [x] **P0.8b** From `53af7ea`, reuse_engineer separated [blocked input](../tests/test_live.py) from processing time and signalled terminal timing errors. test_verifier reproduced the original failure and checked [both input paths](../tests/test_windows_camera.py). ui_reviewer reviewed the stop and return flow. Coordinator integrated [read-only recovery](LiveRun.md#interrupted-timing) and [Chrome tests](../frontend/tests/timingFailure.browser.mjs). `python dev.py changed` passed 136 Python tests, 140 Node tests, the production build and both Chrome exercises. The six paced trials matched P0.8a clock and evidence digests and decoded clip counts. A separate FFmpeg replay through LiveSession and the stop endpoint recovered A through 2,682 positions and five laps on the Windows path and B through 3,750 positions and zero laps on the phone path. Both returned the flagged 503, released the input and reopened. These trials substituted recordings for physical inputs.
  * [x] **P0.8d** From `4ec6c22`, reuse_engineer centralized timing failure classification. test_verifier reproduced the missing reason on the baseline and checked [bounded SQLite and ENOSPC](../tests/test_windows_camera.py). ui_reviewer reviewed the bilingual warning. Coordinator integrated [Chrome recovery](../frontend/tests/timingFailure.browser.mjs) and [two paced recording controls](IdentityStorage.md#sqlite-page-exhaustion). Both retained exactly the committed measurements, released the input and reopened. `python dev.py changed` passed 137 Python tests, 140 Node tests, the production build and both Chrome exercises. Only the measurement connection was capped. Revert this stage to restore the generic warning without changing the catalogue.
  * [ ] **P0.8c** Repeat under sustained physical input, loss and reconnection with constrained storage. The Windows test host exposed no DirectShow camera. Keep the hardware gate open.

## Continuous timing

Coordinator owns this branch from `668f03e`. See the [plan and acceptance gates](ContinuousTiming.md). Keep these priorities separate from earlier activity work.

* [x] **Application · P0.1** Journal timing and rotate optional media. Verify recovery and bounded buffers.
* [x] **Domain · P0.2** Admit moving cars, retain short losses and return to standby.
* [x] **Domain · P0.3** Commit independent Stints and laps. Keep concurrent cars in one Run.
* [x] **Workspace · P0.4** Revisit identities conservatively. Expose automatic timing, saved results and corrections.
* [x] **Verification** Run the integrated suite and private CPU comparisons. Document unresolved limits.
* [x] **Workspace · P1.1** [Dedicated timing board with capture health](ContinuousTiming.md#timing-board).
  * Coordinator from `f07facc`. Reuse delivered automatic capture status. Independent verification covered commit timing, rejected photos, the disk probe and real Stint closures. UI review caught stale clocks and Escape priority. Coordinator integrated the bilingual controls and [two recording comparisons](ContinuousTiming.md#verification-record). All 451 sampled board snapshots matched. B still produced zero laps.
  * `python dev.py changed` passed 153 Python and 143 Node tests, the build and both Chrome exercises. After layout and keyboard refinements, `python dev.py web`, the activity Chrome fixture including ending from the board, and a separate compact and large display check passed. Use **Back to camera** or Escape for fallback. The board remains experimental pending P0.8c and P1.4.
* [x] **Workspace · P1.2** [Session dashboard and comparison by vehicle](ContinuousTiming.md#session-dashboard).
  * Coordinator from `cc84e3a`. Reuse implemented the saved lap routes. Verification reproduced missing endpoints at baseline and checked the candidate with encoded MP4s. UI review caught focus and restart issues across segments. Coordinator integrated the shared totals, correction workflow and bilingual playback. [Two recording comparisons](ContinuousTiming.md#verification-record) matched the journal before assignment, after assignment and after undo. A had 16 replayable laps and B had zero laps.
  * `python dev.py changed` passed 512 Python and 144 Node tests, TypeScript, production build and three Chrome exercises. After tightening the frame rate check and correction assertions, all nine [video tests](../tests/test_practice_video.py), the [dashboard exercise](../frontend/tests/runDashboard.mjs) and both recording comparisons passed again. Close the dashboard to use history independently. No migration is needed.
* [x] **Application · P1.3** [Review history during capture with independent navigation](ContinuousTiming.md#concurrent-review).
  * Coordinator from `9f78980`. Reuse added a read-only Session lap cursor. Verification reproduced four missing route cases and exercised [commit visibility, blocked media and edit guards](../tests/test_live_review.py). UI review caught the modal stop conflict, keyboard focus and unfinished media requests. Coordinator integrated the capture views, inline playback and [Chrome checks](../frontend/tests/liveReview.browser.mjs).
  * `python dev.py changed` passed 519 Python tests, 144 Node tests and the build. After the UI refinements, the production build, Node suite, six isolation tests and all three Chrome exercises via `dev.browser_tests()` passed. [Two recording exercises](ContinuousTiming.md#verification-record) preserved observations and totals with concurrent history reads. Use the camera view for fallback. Physical endurance remains pending under P1.4.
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
* [x] **Media** Handle overstated frame counts without hiding decode failures. From `f5cc38d`, reuse_engineer shared visible frame verification and recovery checks. test_verifier reproduced the failing default range and added [trimmed and damaged clips](../tests/test_video_frames.py). ui_reviewer found stale Run bounds and cold cancellation risks. Coordinator integrated saved ranges, one preview and upload clock, and [two full replays](ReviewVerification.md#visible-recording-frames). `python dev.py changed` passed 495 Python tests, 141 Node tests and the build. After the range label change the web suite, build and both Chrome exercises passed. After the final timestamp gap fix 114 targeted Python tests and both recording comparisons passed. An unverified endpoint still uses the reported count. Revert the stage as a unit.

* [x] **Engine** Review tracker adapters separately from activity and map changes. From `3254dd0`, reuse_engineer unified [selection and recovery](../src/core/tracker_factory.py), ui_reviewer identified the short path crash and test_verifier reproduced the failure and covered all four engines in [adapter tests](../tests/test_tracker_adapters.py). Coordinator integrated the low frame rate replay, [change selection](../qa_plan.py) and [two-recording comparison](ReviewVerification.md#tracker-adapters). The focused run passed 310 tests. The final `python dev.py changed` ran the full plan and passed 485 Python tests, 141 frontend tests and the production build. Both Chrome exercises passed separately. Physical inputs and independent identity labels were unavailable. Revert this stage together to restore the old worker and live contract.

## Evidence

### Vehicle library feedback

The [library workflow](Practice.md#automatic-practice-timing) records a label only after an explicit assignment or confirmation. Each label refers to a Stint and follows its current identity. Refit the existing kernel classifier from bounded confirmed views outside the catalogue transaction and camera lock. Require agreement between the learned margin and nearest view. Reject overlaps and leave ambiguous photos unassigned. The model affects suggestions only. No weights or photos are uploaded.

Replay the two 1280 by 720 extracts from [the return tests](#fast-returns-after-short-simultaneous-losses). Use the unmasked observed boxes as reference labels, add three pixels of padding and encode JPEG at quality 92. Train a separate gallery for each pair using the first one, two or five frames listed below. Evaluate each later crop as a separate unknown identity with no occupied targets. This measures agreement with a tracker on correlated crops, without independent human labels. The development previews informed foreground masking and are excluded from the counts.

* A, cars 4 and 5. Train on frames 270, 330, 355, 450 and 475. Query every seventh frame from 513 through 729, skipping preview frames 510, 530, 550, 570 and 600 and missing observations.
* B, cars 16 and 17. Train on frames 630, 650, 680, 700 and 720. Query every fifth frame from 901 through 1059, skipping preview frames 890, 915, 935, 965 and 995 and missing observations.

| Clip | Photos per car | Agree | Disagree | No suggestion |
| --- | ---: | ---: | ---: | ---: |
| A | 1 | 30 | 6 | 22 |
| A | 2 | 39 | 5 | 14 |
| A | 5 | 35 | 5 | 18 |
| B | 1 | 14 | 12 | 37 |
| B | 2 | 14 | 11 | 38 |
| B | 5 | 32 | 1 | 30 |

More examples did not always improve coverage. Keep human approval and avoid interpreting these results as live recovery accuracy. A Chrome check with 14 temporary Stints from A confirmed that four labels led to eight suggestions. Accepting a suggestion increased the training count to five. Undo, removal, another undo and reload restored four labels and eight suggestions. Roll back by reverting the feedback commit. The previous build ignores the additive feedback table and keeps assignments.

### Long gaps with low-saturation liveries

Codex started from `d2affa4` and tested the live Practice matcher on [the same two extracts](#fast-returns-after-short-simultaneous-losses). This experiment uses a per-track median of chroma, white coverage, light level and center contrast. Two cars disappearing and returning together can share a lighting shift. Require independent separation before and after the gap, consistent ordering on alternating samples and three distinct votes before resuming. Existing review and lap barriers remain in effect. No cross-Session identity or trained weights are saved.

Use zero-based frames at 1280 by 720. Run Discovery continuously. Freeze the unmasked observed boxes as the reference. Mask the boxes with the specified IDs before Practice.step, using a fresh temporary catalogue per trial. The pair control retains only reference boxes of the two cars throughout. Use the modal numbers from the 30 frames before masking in that control. In the field trial retain all other observations. Inspect three seconds after the gap and count a return only when the original number is observed on the exact reference box. This measures agreement with the tracker on sampled video, with visual spot checks. It cannot measure absolute accuracy. No independent test set was used.

| Clip and reference IDs | Hidden frames inclusive | Pair IDs recovered before / after | Full field before / after | First correct pair outputs after gap |
| --- | --- | --- | --- | --- |
| A · 4 and 5 | 360–449 | 0 / 2 | 0 / 2 | 36 and 36 frames |
| A · 4 and 5 | 360–509 | 0 / 2 | 0 / 2 | 36 and 36 frames |
| B · 16 and 17 | 720–899 | 0 / 2 | 0 / 0 | 70 and 70 frames |
| B · 16 and 17 | 720–959 | 0 / 2 | 0 / 0 | 75 and 75 frames |

In the pair control, individually masking each car restored five of eight hidden identities. When only one car returned after both disappeared, five of eight regained the correct number and none took the absent number. Repeat with A frames 300–419 and B frames 710–919. Both pairs recovered in isolation, while only 5 recovered in the full field on A and neither recovered on B. B had prior identities under review and all 24 temporary slots in use. Other tracks claimed returning observations in the shorter trial. Do not promote uncertain histories to resolve contention.

Unmasked observed boxes, IDs and lap lists matched the baseline over 900 frames on A and 1,799 on B. The seven-frame double mask on A also matched the previous fix. `python dev.py changed` passed 70 tests in 66.2 seconds. Keep full-field B and single returns open. Revert the long-return change to restore the previous descriptors and matching policy. There is no database migration.

### Per-recording ReID reuse

Codex compared the existing appearance model with `9962c34` using [recordings A and B](#fast-returns-after-short-simultaneous-losses). Use the same local extracts, resize to 1280 by 720, and take the median of 15 frames at indices floor(0.55 × fps × k), k from 0 to 14. Use TrafficTracker.try_create with appearance learning enabled. After the seed, time 12 seconds of tracker updates excluding decoding. Set OpenCV and OpenBLAS to one thread. Count calls and input rows to AppearanceHead.__call__, including model checks. Training steps use separate matrix operations.

| Clip | Seed frame and boxes (x, y, width, height) | Calls before / after | Encoded views before / after | Median update total before / after |
| --- | --- | --- | --- | --- |
| A | 0 · (782,273,35,26), (232,266,17,10), (737,186,12,18) | 311 / 194 | 1,972 / 906 | 2.494 / 2.466 s |
| B | 11 · (800,378,32,16), (218,360,38,21), (1148,358,13,13), (335,247,18,22) | 680 / 473 | 3,749 / 1,846 | 3.343 / 3.312 s |

Three trials per version used the order baseline, candidate, candidate, baseline, baseline, candidate. Both heads became active. The serialized per-frame return values matched byte for byte across all trials, with two appearance returns on A and eight on B. Timing ranges overlapped. These results establish reduced encoder work and output consistency on these windows. They cannot establish an accuracy gain or a general speedup. Independent labels and the dedicated encoder comparison remain open.

`python dev.py changed` passed 182 tests. The additional live comparison reuse test passed separately. Recompute stored runs after a successful refit. Invalidate recent features on admission of a view, closure or refit. Candidate comparisons are local to a single frame. Revert this change to restore full recomputation. No weights or schema changes persist.

### Fast returns after short simultaneous losses

Codex compared `aefd826` with the fast segment check on 21 December 2026. `python dev.py changed` passed 65 tests in 66.2 seconds. Both recordings informed development. Use a new venue before drawing conclusions about general accuracy. The [synthetic controls](../tests/test_practice.py) exercise missing evidence, competing matches, reversed travel, detection order and passage safety.

Both extracts request 70–100 seconds of video. Indices below start at zero in the local extracts. Keyframe rounding can move the start. Resize to 1280 by 720, run Discovery once, then replay the same detections through Practice with fresh temporary catalogues and a vertical finish from (490, 495) to (490, 715). Only observed boxes count. Check the visible cars against the image before using an unmasked replay as a reference.

* [A, green pair](https://www.youtube.com/watch?v=4wj4kQbuIjo&t=70s), 900 frames at 30000/1001 fps. Use the track polygon excluding spectators. At frame 596 the centers are near (550, 639) and (938, 600). Suppress the trailing car or both cars on frames 597–603. Both variants now restore 5 at frame 604 near (504, 601). The old prediction was limited to 120 ms of a 267 ms interval. The observed displacement exceeded 430 pixels. Stints fell from 12 to 11. In each variant, exact matches to unmasked observations after the gap rose from 0 to 121 of 121 for 5 and stayed at 112 of 112 for 4. Both builds retained 15 provisional laps under the mask and 16 without it. No passage was interpolated across the jump.
* [B, pale pair](https://www.youtube.com/watch?v=bsX6aDoGSkA&t=70s), 1,799 frames at 60000/1001 fps, full image. At frame 709 the centers are near (934, 585) and (1145, 555). Suppress both on frames 710–721. At 722 the baseline assigned 17 to the trailing car. The new check restores 17 near (504, 602) and 14 near (757, 641). Exact matches to unmasked observations from 722 onward rose from 0 to 17 of 17 for 14 and from 0 to 670 of 673 for 17. Three positions were missing at 901, 904 and 1247. Masking only 14 restored both at 722. Neither build timed a lap with this finish on B.

Unmasked observed IDs, boxes and lap records matched across builds on both clips. Keep one car hidden for three extra frames after each double mask, in turn. The visible car kept its number in all four controls. Delayed re-entry still has gaps, including 5 when hidden through 606. These are limited observed checks and replay consistency counts. Full physical identity, the earlier Hong Kong gaps and live hardware remain open. To roll back, revert the fast return change. No storage migration is needed.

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
