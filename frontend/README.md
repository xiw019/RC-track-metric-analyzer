# Studio frontend

Start with `python dev.py` from the repository root for a live preview with its own recording library. Use `python dev.py changed` for local edits. Frontend changes select Node tests, TypeScript and a production build. Use `python dev.py web` to request that scope explicitly. See [verification levels](../docs/Development.md#choose-a-check).

Run `python dev.py browser` from the repository root to exercise the built workbench in Google Chrome. Install the [development dependencies](../docs/Development.md) first. The [browser runner](tests/runDesk.mjs) compares rendered telemetry with API data at 201 positions in both speed units. The [shared exercise](tests/desk.browser.mjs) also accepts a private runner with a screenshot callback. Keep private recordings and captures outside Git.

The desktop application and local server load `src/main.tsx`, which mounts `src/Studio.tsx`.

* Studio.tsx opens the Session catalogue unless a tracking job needs to resume. It owns the selected Session ID, editor requests and app settings. Keep the current editor mounted until the next source loads successfully.
* [ActivityWorkspace](src/activity/ActivityWorkspace.tsx) loads activities, Events and the track library. The [Run list](src/activity/RunList.tsx) groups source actions by outing. The [forms](src/activity/ActivityForms.tsx) submit edits. Dropping on the Session list creates a dated Session with Run 1. On the open Session, a drop and **Add run from video** share one command that saves the next Run with its source. A drop in **Link video** selects an asset for the current Run. The server assigns names to unnamed Runs. Pass the source link ID into the editor so multiple Runs can share media with independent results. See [identity and ownership](../docs/Architecture.md#identity-and-ownership) and [the Chrome exercise](tests/runActivities.mjs).
* Workspace.tsx coordinates the editor. The navigation reducer in `flow` separates the visible surface from the current editing step. Only the editor may start automatic calibration or car searches.
* The hooks in `analysis` own range selection, vehicle selection, naming and detection. The outcome helpers format completion diagnostics. [TrackingRepair](src/analysis/TrackingRepair.tsx) offers gap repair and rename for saved tracks in the Cars step.
* analysis/workbench/session.ts converts a Run source and its results into one timeline. Distance comparison requires complete traces. Missing data never changes the destination.
* analysis/workbench is the only analysis surface for a recorded Run. It contains the analysis pages, drawing helpers, playback controls and the Export menu. React mounts ReportView in a shadow root. The view routes input to report.ts. The renderer owns the media and clock. The alignment helpers convert between time and distance, while channels.js caches one chart layer per canvas. Test the scripts together in tests/lapComparison.test.mjs.
* The imports in pit.css preserve the cascade across the files in `styles`.
* `calibration` handles the lens, driving mask, grid and tile fit. The tile geometry helpers run without React. The finish line and calibration hooks manage separate editing steps. The four modal editors share [EditorDialog](src/calibration/EditorDialog.tsx). Editors that mark a picture share [ReferenceFrame](src/calibration/ReferenceFrame.tsx) for zoom, loading and pointer positions and `usePointDrag` for handles. Each editor keeps its own geometry, undo and save rules.
* `library` contains transient editor state and setup drafts keyed by source link. The editor and workbench both return to Sessions.
* `replay` holds the setup canvas (RacePlayer), frame lookup, gap navigation and the lap table export. Its playback clock synchronizes media frames and the still image fallback with the chosen range. Live uses the same clock.

When changing navigation, test all three drop targets and the file picker. Try a single lap, a complete session and a failed load. Verify the editor is absent during analysis. Check the return path from track setup, the finish line and car selection, and the Export menu, in both languages.

Run `npm ci` in this directory to install dependencies. Use `npm run build` to check the types and create the desktop assets in `dist`. Run `node --experimental-strip-types --test tests/*.test.mjs` to check replay logic.

## Run replay verification

The development build opens **Run overview** on the absolute frame axis. A row opens one lap. Check multiple rows to overlay their measured lines and channels in **Lap Analysis**. Cameras use two decoders at most. Distance sync aligns the clips by reference position. Time sync compares elapsed time since each crossing and holds a shorter lap at its finish. The focus lap drives the clock. Charts and signed gaps always use distance. Missing observations stay empty. Incomplete profiles keep the existing timeline and replay tools.

[Selection](src/analysis/workbench/selection.ts) orders the focus, reference and overlays. [History](src/analysis/workbench/history.ts) keeps up to 32 source selections in the current window and drops a bookmark when timing changes. The bookmark stores indices, timing and position. It retains no frames or sample arrays.

Baseline `2b4a91d`. Selection and observed boxes landed in `a6b95f2`. The two views and [browser checks](tests/runDesk.mjs) landed in `ded3b78`.

* `python dev.py check` passed 308 Python tests and the frontend suite during implementation. The final branch check with `python dev.py changed --base origin/main` passed 100 frontend tests, the production build and both Chrome exercises. Chrome compared 2412 values across 201 positions and two units. The median synchronous input handler time stayed near 0.2 ms in the fixture. This excludes video decoding and composition.
* Private CPU runs covered 0174, white practice and Hong Kong 2023. They produced 4, 13 and 4 timed laps. Raw tracks, results and CSV and JSON exports matched the saved baseline after normalizing the source identity and bird image URL. The JPEG bytes matched. Chrome verified source playback, three lap overlays and two car playback. The S3 jump landed at Green frame 491 and Red frame 1327. The private Windows server logged connection resets during media switches. Chrome completed without page errors or API writes.
* No desktop installer, GPU run, native WebView or macOS check was performed. The browser checks do not measure sustained memory use. Revert the guide update, the workbench change and then the selection change to restore the former layout. No data migration is needed.
