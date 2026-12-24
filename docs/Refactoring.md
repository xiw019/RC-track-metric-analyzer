# Module guide and regression checks

## Where a change belongs

The editor prepares data. Opening a recording for analysis should never start a search or a tracking job. The [frontend guide](../frontend/README.md) maps the editor and playback modules.

* `flow/navigation.ts` keeps the visible surface separate from the editing step. A user can visit the library without losing the current calibration step.
* `analysis/useCarDetection.ts` owns the active request. A manual selection cancels the scan. A late response cannot replace the next selection.
* `calibration/tileGeometry.ts` holds the existing fit checks and grid seed calculations. The three zoom controls share the same buttons and retain their individual reset behavior.
* `replay/usePlaybackClock.ts` owns frame callbacks and timers. Its cleanup cancels the active callback or interval when playback stops.
* `analysis/workbench/session.ts` defines the compact sample tuple. The analysis frame receives recording data through `mountDesk` after its static document loads. Keep recording values out of script source.
* `analysis/workbench/channels.js` draws the static traces once for each combination of canvas size, pixel ratio, language, page, unit, cars, laps, sector and channels. Scrubbing updates markers and the cursor. Replacing the canvas discards its cached layer.

## Server boundaries

Each call to `create_api` builds one recording store, one result service and one tracking queue. Authentication, desktop access checks, static assets and shutdown belong to the application. The seven route modules register recordings, calibration, tracking, results, exports, activities and the track library. The historical ZIP snapshot registrar has been removed. See the [0.4.8 architecture](Architecture.md) for dependencies and write boundaries.

Keep the shared recording lock around recording writes and the projection lock around overhead rendering. Tracking and frame detection use the same worker. A cancelled job must leave the previous published track intact. The samples module serializes observations and restores the saved prefix when a driver resumes tracking. Live results and snapshot creation use the same result service. Reopening a snapshot reads stored data.

The tracking and calibration engines under `src/core` retain their original calculations. In particular, `TrafficTracker._reacquire` matches chains of observations against multiple cars. Any future optimization needs crowded examples with occlusions and known identities. The grid detector ranks proposals and limits the number of attempts. Profile proposal generation and lattice fitting separately before considering changes to that order.

## How to check a refactor

1. Use [incremental checks](Development.md#choose-a-check) while editing. Run `python dev.py check` for integration or `python dev.py release` for full automated verification including Chrome. Apply the remaining checks to affected workflows and complete them for releases.
2. Work on a copy of a recording library. Open an untracked recording, a partial analysis and a complete session. Test an unsuccessful load. Check that a previous session remains usable.
3. With a Playwright page connected to an isolated instance, open an analysis with two comparable laps. Import `checkDesk` from `frontend/tests/desk.browser.mjs`. Call `await checkDesk(page)` with English selected. An optional second argument receives a capture name at each screenshot position. Compare each returned trace against the same recording in the baseline build.
4. Compare the OpenAPI document and full results for each recording. Hash both CSV and JSON response bodies. For a fresh import, compare every field except the assigned video identifier, plane key and generated image URL.
5. Extract the Windows setup into a new portable test directory. Verify both the worker and WebView2. Keep recordings, screenshots, installers, packages and generated data outside Git.

## Windows validation against ce159ff

The frontend suite passed 88 tests and the Python suite passed 234. Three recordings with 21 laps produced identical result objects, schemas and export hashes. A separate CPU import detected 53 calibration points and tracked 2362 frames over four laps. Only the three generated identifiers above differed.

The browser exercise covered five views at 1080 × 720, 1366 × 768, 1440 × 900 and 2560 × 1370. It also captured a Chinese view. Across 21 captures, at most 0.05 percent of pixels differed in any one image. All six readouts matched at each of the 201 positions in both speed units. No analysis step submitted a write.

The median time for the slider input handler fell from 0.9 ms to between 0.3 and 0.4 ms on the test machine. The 95th percentile fell from 1.3 ms to between 0.5 and 0.7 ms. These are synchronous script timings. They exclude decoding, compositing and inference. A separate sample of the JavaScript heap after garbage collection was about 7.6 MB in both builds. Video preview requests varied between runs, so these checks establish no reduction in memory or network use.

The native smoke test used the extracted payload and a temporary host with a separate instance name and state directory. This let the installed application stay open. The test covered language persistence, replay, setup, saved sessions and return navigation. It did not exercise an in place upgrade, CUDA or macOS.
