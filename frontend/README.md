# Studio frontend

Start with `python dev.py` from the repository root for a live preview with its own recording library. Use `python dev.py web` to test and build the interface.

The desktop application and local server load `src/main.tsx`, which mounts `src/Studio.tsx`. The standalone review uses `src/Offline.tsx`. Both entries share the data types and theme at the root of `src`.

* Studio.tsx owns recording requests, app settings and the library. Keep the current session mounted until the next recording loads successfully.
* Workspace.tsx switches between analysis and editing. Only the editor may start automatic calibration or car searches. Completed tracking returns to analysis.
* analysis/workbench/session.ts converts live and saved recordings into one timeline. Distance comparison requires complete traces. Missing data never changes the destination.
* analysis/workbench contains the analysis pages, drawing helpers and playback controls. The scripts share a document inside an iframe. Test them together in tests/lapComparison.test.mjs.
* The analysis folder also contains the range editor, engine controls, job polling and car names.
* `calibration` handles the lens, driving mask, grid and tile fit.
* `library` groups local recordings and lets users find them by folder or file name.
* `replay` draws the video overlays, camera views and charts. It also owns lap timing and CSV export.

When changing navigation, try a raw recording, a single lap, a complete session and a failed load. Verify the editor is absent during analysis. Check the return path from track setup, car selection and export tools in both languages.

Run `npm ci` in this directory to install dependencies. Use `npm run build` to check the types and create the desktop assets in `dist`. Run `node --experimental-strip-types --test tests/*.test.mjs` to check replay logic.

Use `node export-review.mjs <session directory>` to build a portable review from a local session. Keep recordings, exported reviews and generated assets outside Git.
