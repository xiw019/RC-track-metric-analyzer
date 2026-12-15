# Studio frontend

The desktop application and local server load `src/Studio.tsx`. The standalone review uses `src/Offline.tsx`. Both entries share the data types and theme at the root of `src`.

* `analysis` contains the range editor, engine controls and car names.
* `calibration` handles the lens, driving mask, grid and tile fit.
* `library` groups local recordings and lets users find them by folder or file name.
* `replay` draws the video overlays, camera views and charts. It also owns lap timing and CSV export.
* `legacy` keeps the earlier interface separate from both current entries.

Run `npm ci` in this directory to install dependencies. Use `npm run build` to check the types and create the desktop assets in `dist`. Run `node --experimental-strip-types --test tests/*.test.mjs` to check replay logic.

Use `node export-review.mjs <session directory>` to build a portable review from a local session. Keep recordings, exported reviews and generated assets outside Git.
