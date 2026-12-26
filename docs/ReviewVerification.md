# Timing and identity verification

## System rebuild from 94622bc

Baseline at 94622bc by the git archive count is 47,410 production lines. Python 18,316, TS 8,400, TSX 19,443 and JS 1,251. CSS is 9,977. Tests are 17,980 Python and 11,442 client lines. The review ran on a Mac with a fresh Python 3.11 and Node 22 environment. No recordings, weights, camera or Windows packaging were available there.

**Review evidence.** Exact six-line clones are zero in Python and in TS, TSX and JS. Three Python symbols and four test-only client exports are unused. No unreferenced CSS class or unused dependency was found. About 56 of 1,386 locale keys have no source string. Hook counts are 217 `useState`, 60 `useEffect`, 27 `useLayoutEffect` and 59 `useRef`. All 100 routes except the saved report read have a client caller. Synthetic reports for six cars reach 30 MB at 18,000 frames and 90 MB at 54,000 frames, above the 32 MB cache limit. These timings are from an M4 Pro and are not comparable with earlier Windows numbers.

**Stage results through dbc50a9.** Production is 41,181 lines, 6,229 below the baseline. Python 18,067, TS 7,425, TSX 14,438 and JS 1,251. CSS is 6,908. Workspace is 868 lines and RacePlayer 562. Hook counts fell to 192 `useState`, 52 `useEffect` and 48 `useRef`. Verified 783 Python tests with two Windows skips, 205 client tests after 33 left with deleted modules, TypeScript, the production build and all three Chrome fixtures on macOS. The safety net adds an HTTP contract snapshot, recorded and Live goldens and a parity check where both clocks agree to about 1e-14 s on one trajectory. Seven designated recordings are available locally. Model weights, a camera and Windows packaging are not.

**Estimated reach.** The quality review estimates 44,420 with the single analysis surface, the manual Live retirement and cleanup, 42,320 with storage and calibration consolidation and 39,670 only with tracker deletion, which stays out of scope. Estimates are unmeasured until each stage lands.

**Recorded storage, R56.** Removed `track_publication.py`, `measurement_index.py`, `report_cache.py`, the four setup files, the alias files, the digest versions and the receipt columns that pinned a staged file. Recorded setup, analysis generations and laps are rows in `run-library-v5.sqlite3`. Tests cover a failed insert of the analysis or lap rows and an interrupted commit, which leave the previous analysis and no staged samples. They cover a worker killed before and after the commit, two threads saving setup from one revision with exactly one conflict, standings after the samples files were deleted and a timing-only Run that is ready without a report read. On the synthetic oval on an M4 Pro, medians of five runs moved as follows. A repeated report read rose from 2.4 ms to 11.4 ms without the cache and the first read fell from 18.5 ms to 15.7 ms. A single lap read fell from 10.6 ms to 5.4 ms. Standings stayed at 2 ms and showed both laps before any report read, where the baseline showed none. Publication rose from 70 ms to 81 ms because it measures the laps. No real recording or long clip was measured.

**Metrics, start line and panel through 9fa5479.** Production is 40,450 lines, 6,960 below the baseline. Python is 17,844 and the client is 22,606. CSS is 6,814. The low point was 39,901 after R56. Automatic recognition, the default start line in both inputs and the recording fixes added lines, and the panel removed 363. Verified 786 Python tests with two Windows skips, 211 client tests, TypeScript, the production build and the three Chrome fixtures on macOS.

**Real recordings.** Seven clips of one car on one circuit ran from import to a report on e987656 with no server traceback. With a finish line chosen to match the historical laps of IMG_0174, laps are 5.333, 5.169, 5.373 and 5.350 s against 5.335, 5.171, 5.369 and 5.349 s. That line was selected for the match, so the result shows stable timing and is not an independent accuracy check. The shared clock returned identical laps before and after R57. With the automatic line, laps are 5.373, 5.251, 5.335, 5.305 and 6.490 s from the recording, and Live fed from the same file differs by at most 7 ms per lap. On IMG_0164 the automatic limits leave out the far straight. After the driver extended the outline and tracked again, unobserved frames fell from 554 to 4.

**Detection model.** `mini-z.onnx` from the v0.4.19 release (SHA-256 `f56f44cc`) found the car in 13 of 14 sampled frames on the CPU. All four false positives lay outside the track. No track area was passed in that check. Two frames per clip do not measure accuracy.

**Browser fixtures.** `cameraSession.browser.mjs` failed intermittently because the paused Playwright clock slipped back by one second. The page timers polled on time. `runDashboard.mjs` hit its time limit after all checks had passed because Chrome hung while closing. Both are fixed in the tests.

**Size after R73.** Production is 39,839 lines, 7,571 below the baseline. Python is 17,608 and the client is 22,231. CSS fell from 9,977 to 6,336. Hook counts are 177 `useState`, 48 `useEffect` and 51 `useRef`. The baseline counts are in the review evidence above. The schema has no triggers.

### Live values and faster recognition

Measured on 25 December 2026 on a Mac. IMG_0170 ran through the real Live pipeline as a camera and through the recorded analysis.

| IMG_0170 | Live | Recording |
| --- | --- | --- |
| Laps, best lap | 6, 5.34 s | 6, 5.34 s |
| Ideal lap | 5.16 s | 5.18 s |
| Lap length | 22.6 m | 22.8 m |
| Peak speed | 29.7 km/h | 29.7 km/h |
| Peak G | 2.53 | 2.58 |

The sectors differ by at most 0.06 s. Each input measured its own floor scale and chose its own default line.

**Recognition.** The old and new search ran on 60 pictures of six clips. With dotted mats the mean fell from 9.2 to 4.0 s and the longest from 13.2 to 4.9 s. The new search found 12 of 12, the old one 11. With ordinary seams both found 19 of 48 and took about 0.9 s. No scale was more than 10% off. Skipping repeated proposals entirely gave one scale 28% off, so they still count as candidates.

### False floor scales and lap length

Measured on 25 December 2026 on a Mac with pictures from seven private clips.

**False scales.** A lattice through the wrong crossings also fits a plane, but no camera sees square tiles like that. The check compares the two tile axes for the focal length that suits them best. In 155 correct lattices the deviation was at most 0.042. In 14 false ones it was at least 0.109. The limit is 0.08.

| Pictures | False scales before | After |
| --- | --- | --- |
| 432 at several compression levels | 7 | 0 |

The seam search now recognizes 78 of 144 pictures, before 69. The search for dotted mats also reads ordinary floors, 69 of 72 at three compression levels and uncompressed, none false. It is the fallback for both. Stacking several frames was tried and dropped, because it found fewer floors (21 of 36, one frame 25 of 36) and gave one false scale.

**Limits.** The check assumes that the camera centre is near the middle of the picture. A crop of 10% on one side gave 0.069 to 0.098, so some of these videos are rejected. A crop of 20% is rejected.

**Marked size.** The same deviation warns about a marked rectangle above 0.15. Of 155 simulated correct rectangles with 3 px of marking noise, none crossed the limit. Exchanged sides crossed it in 95% of cases, a count that is wrong by two tiles in about half, and a count that is wrong by one tile in 4 to 8%. The warning does not replace counting.

**Time gap.** On a simulated circle at a known pace, the roughness of the time curve fell from 7.7 to 0.2 ms at 60 fps without noise and from 8.2 to 4.5 ms with 1 cm of noise. The sector error stayed between 8 and 17 ms.

**Lap length.** Path smoothing covered seven frames at any frame rate. With every second frame removed, the same laps measured 23.1 m, not 24.1 m. Smoothing now covers the same time at each rate. A simulated circle at 30, 60 and 120 fps gives lengths within 1.5 cm, before 7.5 cm.

IMG_0164 measured 24.3 m as a recording and 22.8 m as Live. The recording had skipped its fastest lap, because one frame was missing at the line, and used a longer lap as the reference. Both inputs now use the fastest lap, and the recording gives 23.5 m. The remaining 3% comes from the two separate floor scales, which differ by 1.4% at the median, and from positions that Live did not process. Best lap and peak G agree, 5.16 s and 2.8.

### Recorded laps on the rebuilt system

Measured on 25 December 2026 on a Mac with the CPU engine, from upload to stored laps. Each run used automatic calibration, automatic limits, the first car found and the default line. The clips are private.

| Clip | Length | Recognition | Tracking | Seen | Laps in seconds |
| --- | --- | --- | --- | --- | --- |
| IMG_0159 | 30.0 s | 2.5 s | 7.1 s | 99% | 5.364, 5.059, 5.329, 5.256 |
| IMG_0164 | 38.4 s | 2.8 s | 25.0 s | 100% | 5.402, 5.306, 5.340, 5.417, 5.164 |
| IMG_0170 | 44.2 s | 3.3 s | 26.0 s | 100% | 5.558, 5.416, 5.439, 5.408, 5.466, 5.344 |
| IMG_0173 | 48.3 s | 5.1 s | 29.4 s | 100% | 5.191, 5.293, 5.308, 5.560, 5.311, 5.231, 5.261 |
| IMG_0174 | 39.4 s | 2.6 s | 26.2 s | 100% | 5.373, 5.251, 5.335, 5.305, 6.490 |
| IMG_0175 | 58.1 s | 4.1 s | 45.2 s | 100% | 5.322, 5.199, 5.318, 5.227, 5.081, 5.299, 5.497, 5.288, 5.173 |

Every lap equals the export taken before R68 to the millisecond. The exception is IMG_0164. Its old export had two false laps of 10.641 s and 15.977 s, because the automatic limits left out the far straight. R76 includes the straight, and the car is seen for the whole clip. No independent timing exists for these five laps.

**Live motion, R73.** The same clips ran through the Live receiver, detector, clock and writer in place of a camera. Both columns come from the stored metrics.

| IMG_0170 | Recording | Live |
| --- | --- | --- |
| Laps, best, average | 6, 5.34 s, 5.44 s | 6, 5.34 s, 5.44 s |
| Peak speed | 29.70 km/h | 29.72 km/h |
| Average speed | 14.31 km/h | 13.33 km/h |
| Distance | 176.1 m | 170.4 m |

Live starts after recognition and admission, so its distance is shorter. The test source repeats the last picture after the clip ends, which lowers the average speed. On IMG_0159 the car is hidden for 0.4 s. Before R77 Live split it into two Stints with one lap each. It now keeps one Stint with three laps, a best of 5.07 s and a peak of 27.8 km/h against 27.6 km/h in the recording. IMG_0164 gives five laps in Live, with a best of 5.16 s.

**Short losses in Live, R77.** The check replayed the detections of the six clips through the Live identity engine and removed them for 0.1 to 1.8 s. The same car then continued, or a car with the same paint appeared 1 to 4 s further along the lap.

| Rule | Same car keeps its Stint | Same paint elsewhere wrongly joined |
| --- | --- | --- |
| Before R77 | 73 of 168 | 131 of 672 |
| Route only, rejected | 168 of 168 | 613 of 672 |
| Route and time on the lap before | 167 of 168 | 160 of 672 |

The Activity browser fixture found the fault of the route only rule. Its video jumps by more than half a lap when it repeats, and the rule accepted the jump.

**Two cars, R74.** The test clip is IMG_0170 with the same drive pasted 2.5 s apart in another colour, saved with strong compression. The Mac bundle analysed it.

| Car | Seen | Laps in seconds | Peak speed |
| --- | --- | --- | --- |
| 1 | 100% | 5.560, 5.415, 5.438, 5.404, 5.470 | 29.3 km/h |
| 2 | 88% | 5.557, 5.413, one incomplete, 5.462 | 29.4 km/h |

Live timed the first car for four laps with a best of 5.41 s. It split the second car into two Stints, with one lap between them, after the pasted car was hidden.

**False scale from compression, R74 and R75.** Before the fix the same clip gave a peak of 211 km/h. Recognition had taken the 8 pixel compression blocks for tiles. The check used twelve frames of six clips, each original and at five JPEG qualities, 432 pictures at 1280 x 720.

| Result | Before R75 | After R75 |
| --- | --- | --- |
| Correct scale | 189 | 183 |
| Wrong scale by more than 10% | 24 | 7 |
| Wrong scale on the original pictures | 1 | 0 |

A lattice is rejected when more than 30% of its crossings lie within a pixel of a block corner. Correct lattices had at most 19%, and every error of four times or more had at least 44%. A lattice now needs 20 crossings instead of 16. The seven remaining errors are on compressed pictures. Six are 0.84 to 1.29 times the scale and one is 3.24 times. Blocks that were resized after compression, as in a Live stream from a compressed source, do not lie on the 8 pixel grid and are not covered.

Removing outliers from a lattice now measures only the neighbours of a removed crossing again. All 42 benchmark pictures gave identical points. A picture at JPEG quality 20 took 6 s instead of 17 s. Ordinary pictures gained about 5%.

**Mac bundle.** `apps/macos/build_studio.py --app-only` built the application, and its own Python and FFmpeg repeated the six laps of IMG_0170 exactly. The window itself, the disk image and an upgrade were not tested, and nothing was installed.

**Checks.** 780 Python tests passed with two skipped, 208 client tests passed, and the three Chrome fixtures passed on the Mac. The Windows and Linux workflows passed on GitHub for `c8846dc`. A physical camera, the Windows package and CUDA were not tested.

## Workspace and import cleanup from 488ce18

At 4d3ec94, the 34 production files changed by 316 insertions and 451 deletions. Using the same git archive count, the total fell from 47,545 to 47,410. Python fell from 18,330 to 18,316, TypeScript from 8,444 to 8,400 and TSX from 19,520 to 19,443. JavaScript stayed at 1,251 and CSS at 9,980. Tests gained 85 lines.

Workspace fell from 1,017 to 990 lines, ActivityWorkspace from 570 to 563, ActivityForms from 389 to 354, useActivityCatalogue from 184 to 159 and Studio from 358 to 356. TypeScript AST counts show useState 222 to 217 and useEffect 61 to 60. useRef and useLayoutEffect remained at 59 and 27. Removed the report field relay, independent grid dialog flags, duplicate upload progress and cleanup, separate recording library loader, job source list header, lookup of jobs inside the Session index and second full index read. Shared library reads now support retry in the link form. Session and Run inputs follow the existing server limits of 120 characters for names and 4,000 for notes.

The late queue case requests one index and one Session detail instead of two indexes. Both paths issue two requests. No elapsed time or memory improvement was measured. Recovery tests cover invalid job IDs, missing video IDs, links on another Run, shared assets, offline media and removal between index and detail. The queue remains independent of saved job receipts.

At 4d3ec94, npm test passed 238 cases and npm run build passed TypeScript and Vite. The Python selection covered 57 cases from test_activity_index, test_activity_archive, test_job_restart, test_run_source_ownership, test_web_services and four job visibility, retention and cancellation tests from test_studio_api. The full desktop Chrome exercise passed on the integrated code. A pending outline request timed out on a prior run. The isolated conflict case and the complete rerun passed with the same timeout. The removed-owner case also exposed a missing vehicle summary for the fixture's synthetic empty Session. Supplying that summary preserved the assertion against unexpected alerts.

The activity Chrome exercise passed during R48-R50 integration with simulated Live capture. It covered linked range edits, retrying the recording library after a 503, retaining a newly uploaded selection exactly once and leaving the Run unchanged until confirmation. QA caught the Session date being assigned after upload. The import now takes its date at selection time. That exercise preceded the date fix and R52. The dashboard, physical devices, real video soak and Windows upgrade suite were not rerun in this batch.

## Replacement from 5d6b4cd

The integration source is fd4b90b. Count physical lines from git archive under src and frontend/src, including declarations. CSS is separate.

| Production | 5d6b4cd | fd4b90b | Change |
| --- | ---: | ---: | ---: |
| Python | 18,347 | 18,330 | -17 |
| TypeScript | 8,239 | 8,444 | +205 |
| TSX | 19,071 | 19,520 | +449 |
| JavaScript | 2,509 | 1,251 | -1,258 |
| Total | 48,166 | 47,545 | -621 |
| CSS | 9,977 | 9,980 | +3 |

Production diff across 33 files has 1,054 insertions and 1,675 deletions. Tests gained 87 lines. R43 added six production lines for shared reads, writes, selection and revision checks. R44 removed 17. R45 and the queued input fix removed 613 net. R47 added three lines for keyboard navigation and disambiguation of vehicle names. The replacement retires controls.js, views.js, markup.js, desk.js and desk.d.ts. There are no remaining report data-action attributes or HTML string dispatchers. The recording renderer still uses JavaScript for media, frame updates and charts. Workspace and ActivityWorkspace stay at 1,017 and 570 lines in this batch.

TypeScript AST counts across frontend/src changed from 226 to 222 useState calls, 62 to 61 useEffect, 60 to 59 useRef and 24 to 27 useLayoutEffect. The additional layout effects coordinate the portal, language and focus with mounted controls. These counts describe source structure only. No timing improvement was measured.

Independent QA reanalysed saved A and B results and checked six laps against the previous engine. Static React rendering covered A with two cars and four laps, and B with two cars and two laps including a car without a lap. These checks reused stored samples. They did not decode the original videos or run detection. Malformed results with missing clip bounds or missing or duplicate IDs were rejected.

Chrome exposed a language button attached before portal mount. QA and Quality found stale map layers when React retained a canvas after car and lap changes. Regression checks cover cache reuse and invalidation on the same canvas. The first activity run timed out because the test selected a retired list index. Selecting by source ID exposed an actual queued command entering the editor during a pending switch. Guarding captured events restored the original checks for a single read, failure, focus and playhead recovery. A separate local Chrome probe injected a failure while drawing the lap progression chart. Retry restored the report with one active video source and Escape returned to Runs.

At 4c1c01d, npm test passed 237 tests and npm run build passed TypeScript and Vite. All three Chrome fixtures passed with temporary libraries and simulated camera input. Checks included 2,412 telemetry values, four viewports, bilingual reopening, a delayed source switch, independent draft ranges, Live comparison, vehicle changes, undo, conflicts and clock offsets. The 90 targeted Python checks passed. Physical cameras, long soak tests and the release reference suite were outside this check.

Full Python discovery ran 782 tests in 701.782 seconds. 781 passed. Windows Application Control rejected the temporary test.exe before the Windows upgrade assertions ran (WinError 4551). Standalone discovery with -p test_windows_upgrade.py reproduced the block. No installer or system policy was changed. The branch still needs a passing upgrade check and the private reference comparisons before release.

After R47, npm test again passed all 237 tests and npm run build completed. The dashboard and desk fixtures passed on fd4b90b, including the identity option that collides with New car identity, language changes and Enter on a lap row. The simulated Live exercise ran on 4c1c01d. Earlier runs logged WinError 10054 during local connection teardown. No assertion was relaxed.

At fd4b90b, a separate Chrome exercise used temporary copies of A and B, each in a new catalogue. It imported the asset, seeded the existing tracking samples and supplied fixture geometry for timing. A had 919 video frames and 900 observation frames. B had 2,044 and 1,799. On each of 20 consecutive opens per recording the client checked the car and lap totals, decoded a frame, stepped one frame and returned to Runs. After each exit the primary video element was detached with its source cleared. A showed distinct car and lap labels and opened two comparison players. On B, Enter on a lap button opened Replay. These checks establish media cleanup at the DOM level. They do not measure process memory, validate calibration accuracy or replace the three release reference sets.

## Workspace consolidation from feeb978

At b21dd70 production code totals 48,166 lines, down 63 across 24 files with 366 insertions and 429 deletions. TS fell from 8,253 to 8,239 and TSX from 19,120 to 19,071. Other production languages and CSS did not change. Workspace remains 1,017 lines after absorbing finish dialog coordination. ActivityWorkspace fell from 577 to 570. Removed useFinishLine, useAnalysisRange and useCarSelection. Tests grew by 16 lines.

TypeScript AST counts across frontend/src show 235 to 226 useState calls and one to zero useReducer calls. useEffect stayed at 62 and useRef at 60. The shared guard has three independent instances. The actual state consolidation is four editor dialogs to one, four Live editing fields to one, two Session panels to one and two recording draft states to one. No rendering or latency claim follows from these counts.

Independent checks compared 1,364 Run target combinations and 3,500 camera number choices against feeb978. QA reproduced a lost pick with two queued clicks and verified the functional update retained both and allowed deselection. A hook simulation compared 56 draft snapshots with cc71bc8 across restores, corrections, renames, deletion and range changes. Quality identified an enabled Cancel button while a projection was pending. The new checkSetupDuringJob case delays that read and verifies cancellation is disabled during it and sends a request after failure. Both findings were fixed and reviewed.

At b21dd70, `python -B dev.py changed --base feeb978` passed in 316 seconds. All 235 Node tests passed, followed by TypeScript, the production build and all three Chrome exercises. Coverage included two independent Run drafts, delayed cancellation, failed saves and retries, simulated Live recovery, photo deletion, timing failures, bilingual navigation and two-window conflict recovery. One Windows transport callback logged WinError 10054 on connection close. The intentional final write failure exercised recovery. All assertions passed. No new real-video inference, hardware test, backend unit suite or release build ran in this frontend group.

## Retirement from c2095b4

At b5339e2, count physical lines in tracked src and frontend/src using git archive. Exclude CSS from production totals as in the 84b3b26 baseline.

| Scope | c2095b4 | b5339e2 | Delta |
| --- | ---: | ---: | ---: |
| Python | 18,841 | 18,347 | -494 |
| TS | 8,255 | 8,253 | -2 |
| TSX | 19,207 | 19,120 | -87 |
| JS | 2,546 | 2,509 | -37 |
| Production | 48,849 | 48,229 | -620 |
| CSS | 9,996 | 9,977 | -19 |

Git counted 614 production insertions and 1,234 deletions. The tracker split at b330375 accounts for 351 of the 620 lines and only 24 net lines across that entire commit. The other changes together removed a net 269 production lines, including moving raw journal inspection to tests. Test directories grew by 321 lines and experiments by 278. The code checkpoint across all paths before this documentation update was down 32 lines. From 84b3b26 production fell by 791 lines. The earlier 47,605 reference is still 624 lines lower.

* At R27 the same rotated MP4 preview yielded identical 642-byte JPEGs with six then three SQL statements. After 100 simulated edits the serialized Stint response went from 6,420 bytes at c5f0c5c to 519 at R32 and 461 at R37. Revision stayed 100. Audit tests inspect SQLite. These counts establish no elapsed-time improvement.
* R26 checked 1,260 generated path windows against linear filtering. R28 passed 17 tracker tests and the experiment CLI help check. The early outline exercise timed out once and passed unchanged on retry. R32 passed 278 Python tests, 234 Node tests, type checking, production build and three Chrome exercises.
* R35 ran 261 Python tests before the missing-number guard. A separate 16-test pass included the guard. R36 passed 235 Node tests, type checking, production build and all three Chrome exercises including failed reference images, retry, cancellation, bilingual editing and two-window conflicts. R37 passed 25 focused Python tests covering account isolation, writer contention, photo sources, missing vehicle numbers and test selection. These suites overlap.
* At 582eee1 the source replayed stored observations for A and B against the installed 0.4.18 control. All six comparisons per recording matched, including six laps across both recordings, samples, reports and telemetry. JSON comparisons excluded generated image URLs only. Two CSVs and four JPEGs matched byte for byte. No new inference or installer exercise ran for this comparison.
* The following candidate predates the retirement. Release validation on the integration commit and the private recording gate remain open.

## Braking points and incomplete cars

**Incomplete cars.** IMG_0186 has three cars. Car 01 was seen in 34% of the frames and has no lap, Car 02 has two laps and Car 03 one. The desk used to require a trace for every lap of every car, so it showed only the camera and the overhead picture. Now all three lines, the G meter and the comparison of the three laps are there. A Run without any lap was checked with the laps removed from the report of IMG_0170: the lines and G stay, and the desk says that no lap is complete.

**Braking points.** A zone starts where the car slows harder than 2 m/s² for at least 0.1 s and covers 0.1 m. In the six laps of IMG_0170 each lap has six to eight zones on a circuit with seven corners. The first one starts at 2.1, 2.0, 2.0, 2.2 and 1.8 m. Lap 4 has none there because one frame was missed just before, and a zone whose start was not seen is left out. The full report and the read of a single lap gave the same zones for all nine laps of both recordings. There is no reference from the car itself, so this shows that the points repeat and not that they are accurate. Slowing can be braking, lifting off or a slide.

## Windows 0.4.19 publication

PR #20 merged as `889e965`. The tag and the source tree used for the Windows x64 package match. The release owner approved two substitutions. Windows CI ran the full Python suite including the disposable upgrade test because Application Control blocked that test locally. The two local recordings A and B replaced the three historical reference sets. Checks ran separately across CI and the development PC. Local `dev.py release` remained blocked.

* CI ran 782 Python tests, 238 Node tests, TypeScript, Vite and Chrome. The alignment check requires both SVGs to fit at 390, 768 and 1366 px. Linux Chrome collapsed the Session body after a resize. Removing inline-size containment from the editor fixed this while retaining estimated heights only for deferred Run rows.
* Setup extraction matched all payload files. The packaged engine reopened a Session, Run and vehicle after restart. A and B each exercised CPU Find, a manual box, cancellation, 13 new tracked frames and a second process read. Chrome checked playback, frame steps and language switching. The synthetic floor checked automatic calibration separately.
* Using saved samples and the installed 0.4.18 control, both sets of reports, JSON exports and overhead metadata matched after excluding generated image URLs. Both CSVs and four JPEGs matched byte for byte. The API changed for Session ownership, shared vehicles and report access. No inference accuracy, physical camera or CUDA claim.
* Installer SHA-256 `ebd442afda187504bfda58794ca95ab72937d84b73eda3a95e90886792d0b71f`. Downloaded both public files and verified them against the local artifacts. Backed up the previous CPU application and Library before any upgrade. The local Windows policy blocked the extracted desktop launcher. The existing 0.4.18 installation was retained.

## Windows 0.4.19 candidate

Local source `7593568` passed `python -B dev.py release` in 899.9 seconds on Windows x64. All 770 Python and 232 Node tests passed, including the disposable upgrade check. TypeScript, Vite and all Chrome exercises passed. Logs and comparison outputs stay under ignored local_data. This is preflight evidence only. Repeat the gate on the actual integration commit.

* Built a local candidate with the fresh web build, pinned WebView2 SDK and the existing 0.4.18 CPU runtime, ONNX model and license. Setup SHA-256 was `c7d1de383d498208c64d678ddc73499d5104628419c15b5dab0281d8f44ca87d`. Setup /extract matched all 897 ZIP entries. Engine check reported 106 routes. A second process reopened the same Session, Run and vehicle.
* Imported A (901 frames) and B (1,800 frames) into separate empty libraries. Each exercised CPU Find, supplied manual boxes, cancellation, a fresh 13-frame tracking job, media range access and identical samples after restart. Chrome against the extracted engine verified forward and backward steps, advancing playback and language switching at frames 39 and 622. Automatic calibration on the synthetic floor used 96 points with 0.192 cm RMS. These checks do not establish full-video accuracy or physical camera behavior.
* Separately replayed saved observations using the extracted application code and the same test harness as the installed 0.4.18 control. Both reports, JSON exports and overhead metadata matched after excluding generated image URLs only. All six laps, samples, trajectories and telemetry matched. Both CSV files and four JPEGs matched byte for byte. A and B do not establish the required 0174, white car and Hong Kong comparisons.
* Both official v0.3.0 GPU streams matched their published part digests. Concatenated SHA-256 was `92c06b3d1a2935566e6cd64230c4a2de388011066e0371d9518b01c10d4bad2f`. Setup tests exercised small split and joined fixtures, corruption in each part, truncation and trailing data. CUDA inference, native installed launch and the public download remain unverified.

## Shared vehicle directory and report recovery

**Peer edits and vehicle choices through 9048214.** At 9048214 the branch added 1,780 and removed 1,951 production lines since 84b3b26. Python 18,841, TS 8,255, TSX 19,207 and JS 2,546 total 48,849. CSS 9,996, tests 28,907 and Markdown 5,209 are separate. The additional 28 production lines since 3622cbc disambiguate names, restore focus and retire stale Run routing. The client has 241 state calls, 64 effects, 63 refs, 24 layout effects and 854 import edges.

* Chrome checked simultaneous literal English and Chinese car names, anonymous numbers, keyboard assignment and undo by ID. The new index read initially included availability. Four offline repair cases caught the changing snapshot. Removing media flags preserved all existing equality assertions. All 52 Run, activity API and standings scale tests then passed.
* QA reproduced an empty replay selector in a window opened before a peer attached and adopted Front. On the corrected build both windows played Front without reloading. Removing the temporary video returned 404 on selection and preserved the chosen lap. Restoring it and pressing Retry resumed playback. Only the adopting window wrote a choice. No HTTP interception was used in this check.
* A separate stale single-source fixture opened Side instead of the adopted Front. The corrected writable Open run path spends a Session detail GET to check current ownership. Explicit source buttons skip this read. At 9048214 all three Chrome fixtures passed, including the simulated final-write failure and recovery, saved report, Run return, mixed Run, recording-only directory, lap selection and preview disposal. All 232 Node tests, TypeScript and build passed. The Python checks above cover affected services. Full release verification is still pending.

**Temporary Windows payload at 98f5e68.** Built 897 files from the local frontend and engine using the installed CPU runtime and model. The extracted package passed inference and 106 routes. Each clip was imported through the desktop HTTP API into a separate empty library. Find cars returned candidates, cancelling a tracking job reached cancelled and a new 13-frame job from a supplied box returned identical sample data after a process restart. The preview accepted a range request. This tests fresh inference and short tracking, separate from the saved full-length controls.

The initial automatic calibration request for A exceeded 120 seconds. With a longer client timeout the same API returned 29 grid points in 288.25 seconds for A. B reported no reliable grid in 55.75 seconds. A synthetic foam floor control returned 96 points and 0.192 cm RMS in 12.88 seconds without committing calibration. These are isolated observations under concurrent load. No accuracy or speed improvement is inferred. The package was staged before the subsequent Run fixes and was never installed or published.

**Car records at 3622cbc.** Reusing showLap for both ordinary and fastest laps added 17 production lines and removed 53. Production is 48,821 lines, 199 below 84b3b26. Workspace spans 929 function lines with its proxy unchanged at 32. One new type import connects CarRecords to the existing playback contract. Memoized lap rows receive only the stable action and row inputs.

All 232 Node tests, TypeScript and build passed. The focused Chrome case selected a regular lap and the fastest lap through Car records and checked the selected lap in the timing panel, then returned to the full Run. A second case verified video disposal. Rebuilt standalone HTML for A and B from saved JSON and MP4 previews and opened both in Chrome. Switching from the first car to the other car's fastest lap updated focus and selected exactly one lap. Full playback cleared that selection. Stepping, playback and the selected rate worked without HTTP requests or page errors. This exercises the current offline bundle against stored results without fresh inference.

**Shared playback at 9cbe7f1.** Production added 69 lines and removed 100 since 6635492, reaching 48,857. Relative to 84b3b26 this is 1,691 additions and 1,854 deletions. RacePlayer went from 747 to 727 lines with its decision proxy unchanged at 45. The client has 241 useState calls and 67 functions longer than 100 lines. The shared clock grew by 11 lines as its two callers shed 42. No speed claim.

All 232 Node tests, TypeScript and build passed. Chrome started three frames before the second lap ended and observed playback resume inside its first half. It checked a paused and a pending preview on exit, then verified automatic clip rotation, old media disposal, final position, keyboard restart and Live cancellation. The broader dashboard fixture also passed before the final change to avoid an intermediate pause and share the play rejection guard. These are focused checks on top of the earlier integration pass.

**Integrated check at 478021f.** The broad plan from `python dev.py changed --base origin/main` passed in 874.5 seconds. All 769 Python tests including Windows upgrade, 232 Node tests, TypeScript, production build and the three Chrome fixtures passed. Windows logged a transport reset during navigation. The intentional final-write failure exercised stop recovery. The later focused checks below cover separate commits.

**Vehicle creation at 98bd8e1.** A new regression observed that omitting cross_session during directory creation enabled sharing despite the schema default. With the shared creation rule the second Session sees both names, with sharing off for Copper and explicitly on for Gold. All 47 tests in the vehicle library, recorded assignments, shell, vehicle photo and photo source suites passed in an isolated worktree. Existing anonymous entry naming and name-only scope preservation retain their separate assertions.

At 2d72402 the alias dialog explains the scope of a recording rename in English and Chinese. Chrome checked both messages, a Chinese placeholder and empty input warning, Escape, focus return, a rejected save and an independent pending name. All 232 Node tests, TypeScript and production build passed in that worktree. Three added translation entries bring production to 48,888 lines.

At 478021f the branch added 1,658 production lines and removed 1,793 since 84b3b26. See [size and complexity](#size-and-complexity). Exact duplicate scans found no repeated function bodies of six or more lines under the existing normalization. Import edges increased on both sides. RacePlayer still spans 747 lines and its branch proxy rose from 42 to 45. Workspace spans 938 lines and ActivityWorkspace spans 499.

**Real recording comparison with installed 0.4.18.** Run each source tree in the same Python environment with desktop TestClient and fresh libraries. Import the same copies and publish the same saved observations. A used 900 observation frames from 919 video frames, B used 1,799 from 2,044. Use a 6 by 3.2 metre rectangle from (10,10) to (1268,708) and a finish line from (400,490) to (400,690) on one straight. A full-height trial crossed opposing traffic. The selected line gave two laps each for tracks 4 and 5 in A, zero and two for tracks 14 and 17 in B.

At 478021f both CSV files and all four overhead JPEGs matched byte for byte. Reports, overhead metadata and JSON exports matched after excluding only the generated image URLs. This includes all six unrounded lap times, trajectories and telemetry. OpenAPI changed from 68 to 84 paths with 18 additions and two removals. This comparison uses saved tracking and fixture calibration. The private release controls remain outstanding.

**Windows rehearsal at 478021f.** Repeated the temporary package check below with 897 files. CPU inference and 106 routes passed. The extracted engine reopened the same Session, Run and car in a second process. Setup was compiled only.

At 6700b53 production totals 48,885 lines, down 135 since 84b3b26. Since 2946d78 the 59 additions and 80 removals include the retirement of direct historical Live navigation and the separate camera Session request. Opening a previously Live-only Run now costs one additional results GET to check peer adoption. The Session index uses the same number of database reads.

Before the fix a missing adopted recording left standings pending while navigation chose Live. At 6700b53 all 36 focused Python tests, 232 Node tests, TypeScript, build and the dashboard Chrome fixtures passed. The camera checks cover a 503, a wrong owner, a matching summary without Runs and a late response after switching. The mixed Run check simulates a stale list and zero or one remaining candidates. An additional Chrome check at 360 by 800 used a disposable mixed Run with both tracks files physically moved aside. Preview and back preserved the original selection, focus and pending standings. Explicit adoption restored Live laps of 3 and 4 seconds. No physical camera or fresh model inference was involved.

At 7433f63 production totals 48,906 lines, down 114 since 84b3b26. The two client commits after 603b689 added 99 and removed 113. Extra imports share one time formatter. Five readers now share cancellation and retry. All 232 Node tests, TypeScript, production build and dashboard Chrome fixtures passed. The latter exercised Live pagination after a 503, a failed standings refresh followed by delayed undo, rotated clips, two windows and recording-only identities.

On the same client build, real clips A and B each passed six Analysis Desk close and reopen cycles using saved observations and fixture calibration. Car IDs, lap counts, assignments, replay position and single calibration writes matched the controls. Two video references remained per clip at samples 1, 3 and 6. This is a short regression check without fresh tracking or a long-run memory claim.

A temporary Windows x64 build reused installed 0.4.18 runtime and model files with the pinned WebView2 SDK. ONNX Runtime 1.31.1 CPU inference passed. Setup compiled with a verified 897-file payload. The extracted engine passed its 106-route check. A fresh library saved a Session, Run and vehicle, returned empty standings and reopened the same objects in another process. The test did not execute Setup, launch WebView2, replace the installed copy or verify public release assets.

At fa2b346 production totals 48,920 lines, down 100 since 84b3b26. The additional four lines scope shell event reads to the selected Stints and preserve the missing Session message in a fresh library. All 26 focused standings, shell and Run tests passed. SQL tracing covered a camera adoption followed by a new Live Run after a shell change.

At f9791af production totals 48,916 lines, down 104 since 84b3b26. The two changes after 909266e added 77 lines and removed 80. They retired the private PracticeStore history read and its assignment helpers. The SQL regression first observed a Stints read with only recorded results adopted. It now checks that no Stints, passages, tracks or corrections are read. The recording-only test rejects any construction of PracticeStore during vehicle edits.

The full Chrome command passed at 077777b, including the intentional simulated stop failure. After the backend changes 90 focused tests passed, then 53 overlapping tests passed with the final snapshot simplification and capture guard. These are separate checks. Release verification remains outstanding.

At 077777b production totals 48,919 lines, down 101 since 84b3b26. Since ab59a70 the 157 additions and 127 removals include conflict review, bilingual messages and revision guards. Shared replay reads and media cleanup removed 27 net lines across the two replay commits. No latency or leak reduction is inferred.

* The 03cc21e integration run passed 230 Node tests, type checking and build. Of 767 Python tests, Windows blocked the temporary upgrade executable with error 4551. The unchanged upgrade test passed separately. The combined command did not pass.
* At 077777b all 231 Node tests passed. Chrome exercised concurrent assignments and pending preview teardown. An isolated staged engine using installed 0.4.18 runtime inputs passed its 106-route check and reopened the same Session and Run in a second process. This excludes the native host and installer.
* An intermediate build ran six Analysis Desk close and reopen cycles each for A and B with existing observations and test calibration. Two video references remained at samples 1, 3 and 6 per clip. Both offline exports played without HTTP. This did not rerun detection or the private release fixtures.

Through 418bd16 the changes since 68d561e added 292 production lines and removed 278. Python grew by 2 lines, TS by 60 and TSX fell by 48. Production totals 48,889 lines, down 131 from 84b3b26. The net growth covers reactive car numbers, literal name protection and gesture ownership. Both consumers migrated. No parallel gesture or directory implementation remains.

* At b50a39b the Chrome activity fixture passed with FFmpeg substituting for camera input. It covered cancelling a drag, ignoring a foreign pointer cancellation, saving, reopening, photo scope and a simulated final write failure. Wait for Select cars to become enabled after detection. The editor checks selectionScan and carFocus passed, including two consecutive Escape presses for a time draft and manual selection.
* At 1052a9d all 60 Python tests passed across recording assignments, vehicle library, shells, photo sources, vehicle photos, standings scale, Live review and practice storage. A fresh catalogue with two Stints and two vehicles returned identical numbers, names and sharing flags before and after. SQLite trace counts for GET identities fell from 12 reads to 11, including two named-vehicle reads reduced to one. Summary stayed at four reads. No wall-clock claim.
* At 418bd16 all 40 focused Node tests, TypeScript and production build passed. Chrome mixedRun and recordingDirectory passed against the new server. This increment did not rerun private footage, extended performance trials or release verification.

R12 at 1388941 added 62 production lines and removed 46 for 48,891 total. The language subscription replaces cached translated labels and the Session's extra identity map is gone. All 26 vehicleChanges, runRows and workbench tests, TypeScript, production build and dashboard_browser_fixture passed. Chrome covered two windows, both languages, anonymous numbers, a literal name matching the dictionary, draft selection and trace reuse. Test the language switch in the directory and Session views. The mounted replay panel covers the underlying switch.

From 55686fb through 2275570, production added 140 lines and removed 136 for 48,875 total. The report consolidation retired parallel state and version checks. Shared vehicle options, common validation and directory projection replaced per-editor variants. Creation now selects the saved identity and prevents unchanged submissions. This increment added four net lines with all callers migrated. The total remains 145 below 84b3b26. No database or installation change was required.

* 34 Python tests passed across test_recording_assignments, test_vehicle_library and test_vehicle_shells. Both routes reject the same invalid names. Live and recording views expose matching vehicle IDs, names and Session numbers. The existing tests cover visibility, reuse, scope, stale writes, overlap and undo.
* 51 Node tests passed across vehicleChanges, runRows, setup and openRecording. The production build and TypeScript check passed.
* Isolated Chrome exercises passed trackingReconnect, mixedRun and recordingDirectory. A simulated 503 retained the proposed name and selection. The retry created one car and disabled unchanged assignment. The recording-only library could rename and reopen it. Tracking recovery rejected a substituted generation and cleared the bookmark on a direct setup conflict. Failures and the peer response were injected in the browser.
* This targeted pass did not rerun the full suite, performance trials, long replay loops or physical camera checks. The route validation change was covered by the final Python pass. Full release verification remains pending.

## Editor and replay review

Start at e8535eb. The branch was clean, 68 commits ahead of 7f61efc and 183 ahead of aefd826 with no incoming changes. End at 7242a95 for production and tests. Read [ownership](Architecture.md#editor-and-replay-lifetimes) and [priorities](ProjectChecklist.md#editor-and-replay-priorities). The user authorized a shorter regression cycle. The broad branch plan still calls for complete verification before integration.

### Engineering changes

Use the counting rules below. Production added 333 and removed 372 lines. Net reduction was 39 lines, or 149 since 84b3b26. The current total exceeds the older 47,605 reference by 1,266. The single editor API costs 22 net Python lines. The former two-request open has no client caller. The independent read routes remain necessary for metadata and post-write refresh. Replacing the calibration-only dialog with useSaveDialog, sharing downloads, removing scan resets and eliminating duplicated player flags retired code in place. No entire feature was removed.

| Measure | e8535eb | 7242a95 plus review notes |
| --- | ---: | ---: |
| Python / TS / TSX / JS | 18,791 / 8,089 / 19,466 / 2,564 | 18,813 / 8,136 / 19,376 / 2,546 |
| Production / CSS | 48,910 / 10,091 | 48,871 / 9,993 |
| Tests / Markdown including review | 28,210 / 5,021 | 28,397 / 5,086 |
| Python / client functions | 1,109 / 2,510 | 1,111 / 2,508 |
| Python / client import edges | 530 / 807 | 531 / 810 |
| Python / client functions over 100 lines | 7 / 70 | 7 / 70 |
| Named TSX components over 200 lines | 16 | 16 |
| Maximum Python / client nesting | 11 / 5 | 11 / 5 |
| useState / useEffect / useRef / useLayoutEffect | 262 / 71 / 64 / 22 | 257 / 69 / 65 / 22 |
| Workspace file / function | 1,060 / 972 | 1,029 / 942 |

Exact duplicate bodies remained zero under the existing six-line rule. The maximum client branch proxy increased from 42 to 44 in RacePlayer. The extra save ref closes the same-turn submission window. Independent Chrome checks found two writes before the guard and one after. The large component count remains open work.

### Matched browser controls

Use a temporary library with 100 Sessions, 20 Runs each, 2,000 views over the same oval file, one measured Run and a fixed device probe. Each 1366 by 768 Chrome context opens the Run, returns and reopens. Check Amber and the 8.001 and 8.749 second laps. Compare e8535eb and ff7a844. These timings predate the final ranking and interval reuse changes. Values are medians in milliseconds except the last column.

| Build and contexts | Home | Open | Return | Reopen | Sampled peak JS bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Start, 10 | 508.40 | 183.05 | 50.05 | 57.75 | 7,186,363 |
| Candidate, 10 | 579.85 | 226.20 | 73.45 | 80.90 | 7,174,033 |
| Start, adjacent 6 | 534.40 | 205.95 | 59.00 | 79.80 | 7,198,267 |
| Candidate, adjacent 6 | 518.15 | 207.40 | 60.90 | 62.10 | 7,238,095 |

All contexts agreed on the business result. Open and reopen each dropped from two API requests to one. Payload grew from 177,756 to 177,776 bytes. Home and return held at eight and three requests. Adjacent reopen API activity fell from 38.60 to 32.15 ms. The independent warm results control varied from 17.434 to 64.172 ms across runs. The reversal between trials prevents a reliable latency claim.

### Functional coverage and limits

* The seven Python suites for report reopen, Run source ownership, offline reports, recording assignments, report exports, Run reorganization and activity API passed 135 tests. A peer calibration write during a warm open fails closed. The complete 763-test baseline was not rerun for this increment.
* npm test passed 230 tests. TypeScript and the Vite production build passed. Chrome exercises covered Run import, shared media, English and Chinese, keyboard and focus, editor conflicts, publication retry, frame fallback, manual selection, simulated Live recovery, dashboard corrections and two-window writes. Activity and dashboard checks ran before the last local sorting and frame cache edits. The editor exercise covers four viewport sizes and 2,412 telemetry values.
* Independent QA forced a preview abort and a 503 at frame 80, stepped right and left and verified playback recovered. Escape cancelled a box before a new drag succeeded. Both lap exports were byte-identical with a UTF-8 BOM, 242 bytes each. Track exports retained 391 lines. The PNG was 1680 by 1126. No write was issued by those checks.
* Independent comparison covered 10,000 randomized lap sets. Ten multi-car comparisons of 1,000 laps performed zero additional time reads. The sorted view is built on demand and reused without mutating the replay rows. Switching 20 clips of 100 frames on 10,000 samples reduced observed reads from 212,000 with a shared interval slot to 12,000 with per-slice keys. This compares two implementations within the round.
* Eighty short writes overlapped two sets of 40 Live reads without data changes. A forced exclusive lock yielded OperationalError and SQLITE_BUSY after 4.834 seconds at cursor 2. Releasing it restored the same cursor and full two-lap history. Fixture diagnostics log the route template and error class without user paths. The historical transient failure remains unexplained.

### Real media on 7242a95

Use disposable copies of the two traffic clips, prior detection rows and rebuilt two-car reports. A has 919 frames with 900 detection frames, cars 4 and 5. B has 2,044 frames with 1,799 detection frames, cars 14 and 17. Each passed six exits and reopens. Frame 80 stepped to 81, names and lap counts persisted, and assignments and replay position survived the return. Boundary cancellation issued no write. One calibration save per clip matched the reference geometry. Separate offline builds passed play, pause, rate, single-lap exit and car changes without network access.

After exits 1, 3 and 6 there were no mounted video sources. Two prior video objects remained reachable after forced GC at each sample. JS heap grew from 4,805,608 to 5,456,008 bytes for A and 4,717,400 to 5,343,560 for B. The short run does not resolve long-term retention. No new inference, physical camera test or extended CPU/GPU soak was performed. The earlier 20-cycle results below apply to the earlier checkout.

## System review from 84b3b26

The starting checkout was clean on `refactor/simplify-live-workflows`. Fetch found no incoming commits from the same remote branch (`7f61efc`, 56 local commits ahead) or main (`aefd826`, 171 ahead). Use fresh libraries for both checkouts. Roll back by selecting the matching build and its original catalogue. Do not attach an intermediate v4 database or copy individual journal tables between versions. No installed files, source clips or model weights changed.

### Decisions checked independently

* Architecture and Core verified catalogue installation, parent visibility, assignment scope and publication. A failed schema installation rolls back. Incomplete writes retain children and their media stamps. Earlier catalogues stay isolated.
* Research compared transaction rollback and batched reads with single-scope reads. Retain the individual selection check on writes. Quality challenged invalid generation bytes and redundant exports. QA reproduced duplicated track IDs and bad summaries and tested recovery, revision isolation and ordered mixed standings. Invalid observations now fail before projection. An invalid index leaves one Run pending until a verified read repairs it.
* Client and Product exercised keyed camera and map reads, manual map editing during a lookup failure, retry, keyboard focus and stale drafts. Performance checked indexed assignment joins and separately measured browser navigation. See [ownership](Architecture.md#system-review-from-84b3b26) and [remaining work](ProjectChecklist.md#system-review-from-84b3b26).

### Size and complexity

Count physical lines including blanks in tracked `src/` and `frontend/src/` files using UTF-8 and `splitlines()`. Exclude dependencies, builds, generated files, media, models and developer utilities. Count CSS separately. Tests include source and browser fixtures under `tests/` and `frontend/tests/`. Documentation includes tracked Markdown. Use `git diff --numstat 84b3b26 -- src frontend/src` and exclude CSS for production churn.

| Measure | Start | Integrated | 478021f |
| --- | ---: | ---: | ---: |
| Python | 18,852 | 18,791 | 18,838 |
| TypeScript | 8,103 | 8,089 | 8,242 |
| TSX | 19,501 | 19,466 | 19,259 |
| JavaScript | 2,564 | 2,564 | 2,546 |
| Production | 49,020 | 48,910 | 48,885 |
| CSS | 10,095 | 10,091 | 9,996 |
| Test and benchmark code | 27,848 | 28,210 | 28,813 |
| Markdown | 4,864 | 5,021 | 5,177 |
| Python functions / over 100 lines | 1,119 / 7 | 1,109 / 7 | 1,111 / 7 |
| Client functions / over 100 lines | 2,522 / 70 | 2,510 / 70 | 2,498 / 68 |
| Uppercase named TSX functions over 200 lines | 16 | 16 | 16 |
| Maximum branch nesting, Python / client | 11 / 5 | 11 / 5 | 11 / 5 |
| Python from-import edges / client import edges | 531 / 803 | 530 / 807 | 534 / 853 |
| useState / useEffect / useRef / useLayoutEffect | 271 / 73 / 65 / 22 | 262 / 71 / 64 / 22 | 242 / 64 / 62 / 23 |

The earlier integrated snapshot added 613 lines and removed 723. The net reduction of 110 leaves 1,305 above the older 47,605 reference. No entire production file disappeared. The 131-line schema replaces scattered DDL, optional table handling and multiple vehicle records. The 37-line keyed read replaces request and cancellation code in three tools. All production callers moved. Removed snapshot aliases, redundant review flags, unused auth helpers and selectors, separate Live crop metadata and the editor loader cycle. The root of the editor remains large at 1,060 lines with a 972-line Workspace function.

Count distinct importing file and import specifier pairs, including client type imports. For Python include the relative level. Count conditional, loop, switch or match and try nesting in syntax trees. Exact body matches of functions spanning six or more lines were zero on both sides using Python AST and whitespace-normalized client text. This misses semantic duplication. The largest Python branch proxy remained 67 in register_live including handlers. The client maximum stayed 42 in RacePlayer. The batched standings function grew from 10 to 18 on the Python decision proxy including comprehensions and boolean expressions, while maximum nesting in its module fell from five to three. Revisit it if more result kinds appear.

### Session scale

Run `python tests/standings_benchmark.py` in each checkout using the same harness. Windows, Python 3.11.14 and SQLite 3.51.1. Each Run has one link to a shared offline file. The published case has 20 laps per Run. Count SELECT and WITH statements separately, then discard three warm-ups and measure 19 calls in process. Check names, ordering, laps and result equality. The following paired workload used the local prototype of the committed benchmark. Times include filesystem probes and vary with machine load.

| Runs and laps per Run | Reads before / after | Median ms before / after | P90 ms before / after |
| --- | ---: | ---: | ---: |
| 1 / 0 | 12 / 5 | 4.38 / 3.45 | 12.58 / 3.78 |
| 20 / 0 | 88 / 5 | 30.13 / 21.39 | 36.95 / 33.07 |
| 240 / 0 | 968 / 5 | 471.43 / 196.52 | 1090.19 / 237.34 |
| 1 / 20 | 15 / 7 | 7.97 / 4.20 | 19.84 / 4.45 |
| 20 / 20 | 148 / 7 | 73.08 / 24.02 | 155.72 / 25.73 |
| 240 / 20 | 1688 / 7 | 819.39 / 267.71 | 943.86 / 348.44 |

The independent mixed board test reads 11 statements with either one or six recording Runs plus Live. The previous path grew from 23 to 58. The 502-Stint history check went from ten to six. An intermediate batched query still used 1,207,700 SQLite VM steps for 480 scopes with three revisions each. Driving the indexed join from the requested keys took 67,800. This last comparison only evaluates the two batch designs.

### Verification levels

* Empty catalogue and real HTTP uploads through TestClient. The two source containers reported 919 and 2,044 frames. Normalization produced 901 and 1,800 frames. Attach a second view of A to B's Run at frames 10 through 21. Verify three distinct links, hide and restore the first Run, reopen the app and compare source file hashes. Seed saved observations, save fixture calibration and verify selected IDs in JSON and one CSV row per sample for each recording. This checks the export contract, not physical accuracy.
* Real playback in isolated Chrome libraries. Copy the original clips with their timestamps. Reuse 900 and 1,799 frames of stored observations, cars 4 and 5 with 664 and 676 samples, and 14 and 17 with 289 and 771 samples. Add a second Session, another view and a simulated Live result. Compare 20 exits and reopens per clip, frame 80 to 81, identity, laps, assignments, drag, Escape and one map save. Check that no active videos remain after exit. The final JS heap samples changed from 6,015,844 to 6,038,776 bytes on A and 5,923,588 to 5,900,456 on B. The two retained weak references at sample 20 are a bound for this run, not a leak guarantee. Map save fingerprints remained `ac3d03be043f9c86` and `bb332eff14403e12`.
* Offline playback. Rebundle two existing measured fixtures and their preview media. Load each HTML file locally. Verify quarter speed, a single lap, full-session return, car switch, next frame, play and pause, with no HTTP requests or page errors.
* Synthetic storage. `python tests/practice_benchmark.py` exercised 100 Runs with two and six cars, 1.44 and 4.32 million positions, concurrent commits, online backup, digest comparison, foreign keys and repeated interrupted-capture recovery. Snapshots took 3.35 and 3.28 seconds. The last two-second process sample recorded 73.4 CPU seconds and a peak working set of 96,186,368 bytes. These are storage-process samples, not whole-app or GPU figures.

### Integration and interactive timing

At `84b3b26`, `python dev.py check` passed 757 Python and 226 Node checks, TypeScript and the production build. At `a503d37` it passed 762 Python and 226 Node checks. After the incomplete-link regression, 762 of 763 Python tests passed in one run. Windows Application Control blocked the temporary upgrade test executable with WinError 4551. The unchanged `python -B -m unittest -v test_windows_upgrade` then passed in 2.42 seconds. No policy change, skipped assertion or installation was needed. At `8867fa2` all 226 Node checks, TypeScript and Vite passed again. React and its type declarations now require at least 19.2. The locked 19.3 packages did not change.

The Track Library source selector returned the same 2,000 available links and labels in the same order as filtering 100 full Sessions with 20 Runs each. TestClient response sizes were 554,092 and 206,941 bytes respectively. Alternating nine pairs on the integrated backend, omitting the first two, gave medians of 540.76 and 188.10 ms. These compare two endpoints on the same build. Opening the library without layouts makes no reference request.

One concurrent Chrome pass saw an unexpected 503 on a Live summary poll with cursor 2. A separate dashboard request lost its loopback connection. A new focus assertion also failed against an earlier bundle and passed against the rebuilt client. Retain the original error assertions. All three final Chrome runners passed sequentially on the production build, including simulated capture and stop failure, linked clip bounds, camera image retry, keyboard focus, multi-window conflicts, bilingual views, 2,412 telemetry values, replay and dashboard recovery. The Windows event loop logged a connection reset during teardown without failing the final desk assertions. In a controlled follow-up, two readers made 40 polls each during 80 short write transactions without errors. An intentionally held exclusive lock produced SQLITE_BUSY and a 503. Releasing it restored the exact cursor response and both original laps. This demonstrates one failure mode. The concurrent pass did not capture its underlying exception, so its cause remains open.

### Browser navigation

Compare `84b3b26` and `8867fa2` on the same Windows i7-12700K with Chrome 159, Node 24.24 and a fixed CPU probe. Seed 100 Sessions of 20 Runs with one shared media asset. Use a fresh 1366 by 768 context per trial. Measure visible home, two displayed lap controls after opening the first measured Run, return to the link and the same lap controls on reopen. The server is already running. This is not native process startup or first decoded frame latency. The hot report read uses two warm-ups and 15 fetches per server.

| Stage | Requests / non-media body bytes on both | Median ms before / after |
| --- | ---: | ---: |
| Home | 8 / 25,125 | 492.55 / 493.20 |
| Open | 2 / 177,756 | 188.70 / 186.00 |
| Return | 3 / 24,988 | 59.45 / 62.25 |
| Reopen | 2 / 177,756 | 62.75 / 67.95 |

Use ABBA groups of five, then BAAB groups of ten, for 30 contexts per build. A is the original build. The first ten suggested slower opening (178.75 to 197.40 ms) and reopening (62.60 to 70.60 ms). Combined results show no consistent improvement across the UI. Reopen still took 5.20 ms longer at the median. The ranges overlapped at 47.9 to 141.8 ms and 50.4 to 108.1 ms. Median reopen time to first byte for metadata was 27.62 to 26.84 ms and results 11.95 to 12.60 ms. The median hot report read was 9.94 to 11.06 ms. Median peak JS heap per context was 7,343,860 to 7,333,491 bytes. Do not infer a rendering cause or an end-to-end speedup from these results.

No new detection, accuracy experiment, physical camera, installed startup, macOS test, GPU sampling, React commit count or overnight soak was run. The existing model was checked in place. Treat simulated time, JS heap snapshots and process samples as separate evidence.

### Earlier verification

The comparison starts at `12492e7`. Stage 1 (`02a3de6`) covers crossing geometry, manual car continuity, identity and feedback undo, video recovery, projection failure and storage policy. Stage 2 shares the tracking, foreground, sample conversion, encoder and asset ID paths. Live and recorded work reserve the same queue. History, online recall, photos and feedback use the same visible Runs.

## Integrated Run workspace

The integrated build was `c58df3d`. The latest [client cleanup](#editor-and-session-recording-tools) is `14fc404` on the development branch. Use an empty library. A rollback requires the matching program and its own catalogue. The new `run-library-v3.sqlite3` leaves earlier libraries untouched. No import, release or installation is part of this check.

### Editor and Session recording tools

Against `f54b00c`, the three changes removed 183 net lines across 26 production files (373 added, 556 deleted). Five test files gained 69 net lines. A TypeScript syntax tree comparison counted 71 → 69 calls to `useState`, 27 → 23 effect and layout effect calls, and 6 → 1 calls to `showModal` in the affected files. Maximum nesting of if statements, conditional expressions, loops, switches and try blocks fell from 3 to 2 in [Workspace](../frontend/src/Workspace.tsx) and 5 to 4 in the language adapter. It rose from 2 to 3 in the Session model because one traversal of Runs and their links now replaces repeated searches.

* `b4ef282` removed 135 net lines. The editor and offline player use the same playback controls. Calibration owns map readiness and the saved finish line. [Car selection](../frontend/src/analysis/useCarDetection.ts) supplies one list for cards, video overlays and click targets. Previously a hidden candidate could intercept a click where it overlapped a visible box. The [Chrome regression](../frontend/tests/selectionScan.browser.mjs) clicks at x = 56, outside the selected box but inside both detections. Only the visible second candidate can be added. A stale setup still blocks the write.
* `7f5058f` removed 20 net lines. The [shared dialog hook](../frontend/src/useModalDialog.ts) closes before removal. Chrome returned focus to Rename car after Escape and Cancel and to Quick guide after Close. The baseline dropped focus to the page. [Rename checks](../frontend/tests/carEdits.browser.mjs) also covered reopening, a pending save, HTTP 409, draft isolation and bilingual accessible names. Each form retains its own save and retry rules.
* `14fc404` removed 28 net lines. [Identify track and Align camera](../frontend/src/activity/SessionView.tsx) share a list of available recordings and keep independent selections. Replay uses the original camera index. Results look up indexes by link ID so omitted cameras leave gaps. With every fourth link offline, [runChoices](../frontend/src/activity/model.ts) read source IDs 7,575 → 75 times for 100 links and 187,875 → 375 times for 500. The full returned lists matched. These counts measure property reads. The [small regression](../frontend/tests/activity.test.mjs) also omits the first camera.

Both recording controls used local copies and saved detections. A (cars 4 and 5) and B (14 and 17) each completed 20 exits and reopens. Car IDs, assignments, lap counts and position matched. Each right arrow advanced frame 80 to 81. No active player remained after exit and two video objects remained reachable at each sampled checkpoint. Boundary edits produced one write per recording with the same payload as before. Offline HTML exports started at frames 44 and 461. Both preserved 0.25× speed on lap exit, cleared the lap on a car change and stepped one frame without HTTP requests or script errors. No detection, ReID or physical camera test ran.

The first dashboard check timed out waiting for a Run summary while another build replaced the test assets. The cause was not isolated. With a fixed build, two independent executions of [the 240 Run test](../frontend/tests/longRuns.browser.mjs) passed at 1366 and 360 pixels with the original timeout. The final `python dev.py changed --base f54b00c` also passed in 322.9 seconds, including all 226 Node tests, TypeScript, the production build and all three Chrome fixtures. The activity fixture intentionally failed a final timing write and verified recovery. Hardware capture and packaging remain separate.

To undo this round, revert `14fc404`, `7f5058f` and `b4ef282` in that order. No API, stored data or installation changed.

### Shared replay and report controls

Against `fa9d71d`, `7c45856` removed 91 net production lines from replay and `bfcc3e2` removed 153 from the workbench. The 12 affected client files including the new hooks gained 423 and lost 667 lines. A TypeScript syntax tree scan over these files counted 41 → 30 calls to `useState` and 16 → 14 to `useEffect`. Counting nested if statements, conditional expressions, for loops, switches and try blocks, the maximum depth fell from 7 to 3 in BirdView and from 4 to 3 in both RaceCharts and the timeline. This is a source comparison. The offline JavaScript bundle grew by 281 bytes.

* [Editor and offline playback](../frontend/src/replay/useRecordingPlayback.ts) share the active car, lap, position, seek and rate. Each entry still chooses its initial frame. The [screen hooks](../frontend/src/replay/useReplayScreen.ts) retain different zero-width policies for the camera, map and charts. The Chrome checks covered rejected fullscreen, Escape and button exits, a 0.25× lap, seeking and returning to the full recording. Independent checks matched all 12 telemetry empty states.
* [Workbench measurements](../frontend/src/analysis/workbench/measurements.js) keep the first fastest index on the mounted car copy. A two-car pace graph with 50, 100, 200 and 500 laps per car read the lap time 10,202 / 40,402 / 160,802 / 1,002,002 times before cleanup and 202 / 402 / 802 / 2,002 afterwards. These are property reads after mounting, not elapsed times. The [regression test](../frontend/tests/lapComparison.test.mjs) failed at 40,402 reads on the baseline. It also checks ties after sorting. Six incomplete report cases check the message and the action independently.
* Each recording completed 20 exits and reopens in Chrome with saved observations. Car IDs, lap counts, assignments and frame 80 survived. Each arrow press advanced one frame. No active player remained after leaving and two video objects were reachable at each sampled checkpoint. The boundary check saved once per library.
* Offline HTML exports of A and B opened without HTTP requests. They started at frames 44 and 461. Controlled variants with zero G and missing G opened at 46 and 0. Native fullscreen worked for both views. Switching cars cleared the lap, selecting the same car kept it and the playback rate survived exit. A first canvas comparison varied on the baseline after hiding and restoring the path. With the image and fonts ready and software canvas rendering fixed, speed, trend and hidden layers matched the baseline on both recordings. The overlay used saved positions on a fixed test backdrop. No tracking or calibration accuracy claim follows.

The initial `python dev.py changed --base fa9d71d` completed TypeScript, the production build and the desk fixture. The process stopped during the activity fixture. Both `tests/activity_browser_fixture.py` and `tests/dashboard_browser_fixture.py` subsequently passed separately on the same build. The final Node suite passed all 225 tests including the pace graph regression. Revert the two client commits in reverse order to roll back. They change no server or library format. Physical camera validation is deferred.

### Retiring unused measurement code at 3883fe1

The only production caller of the old calibration editor supplied four ordered corners and one rectangle. [The measurement function](../src/web/measurements.py) now builds that matrix directly. It retains the centered 20 × 30 m canvas, 100 pixels per metre and the previous error messages. The old warning log for a singular inverse is gone. Grid fitting and lens correction remain separate. Lap timing has one production input. The text summary and two test-only adapters have been removed. No data conversion is involved. Revert `3883fe1` as a unit to restore the old Python interfaces.

* Against `2efa5f4`, 500 matrices and 25 synthetic analyses matched. The [timing tests](../tests/test_session_laps.py) passed all 13 cases on both implementations, including the 0.345 s interval, original sample indices, gate touches, a trapezoid mapped to 4 × 2 m, 10 m travel, 28.8 km/h and invalid inputs.
* The two saved recording controls used cars 4 and 5 on A and 14 and 17 on B. A rectangular and a skewed 6 × 3.2 m calibration each used a vertical gate at x = 640 from y = 360 to 720. For each calibration, the matrix and full serialized analysis matched across 1,340 and 1,060 observations, 1,325 and 1,043 speed values and four and two counted laps respectively. This compares existing observations and does not establish the accuracy of the selected gate or tracker.
* `python dev.py changed` passed 285 tests in 17 affected modules before changing the selection map. All 11 selection tests then passed. Editing only `src/web/measurements.py` now includes all five geometry and timing modules. The staged engine contained 146 files, served 104 routes and reopened the exact Session and Run in a second process.
* The production diff against `2efa5f4` added 14 and deleted 310 lines. The net reduction is 296. Against `38e0ac2`, Python is up 291 lines and TS, TSX and JS are up 1,551. Together they total 49,447 lines, up 1,842. Tests, styles, generated bundles and the test selector are excluded.

The broad Python run started on `2efa5f4` before the cleanup was applied. All 755 tests in the 68 modules other than the blocked Windows upgrade module passed in 656.3 seconds. The affected modules were checked separately on the cleaned code as described above. `python dev.py web` passed all 223 Node tests, TypeScript and production bundling on `3883fe1`. Client and Windows sources are unchanged since the last Chrome run. The branch plan still requires full verification before release.

### Sustained capture with a looped input

The `d15728f` capture code recorded A through FFmpeg with `-re -stream_loop -1` in a disposable library. Over 300.125 seconds, 298 status samples retained the same recording and advanced 300.066 seconds. The stale Close and finish edit both returned 409. Saving once and reopening returned one Run and one playable MP4. The source hash was unchanged.

The initial one-frame count comparison failed. The receiver recorded 8,976 timestamps over 305.2049 seconds and the saved file decoded to 9,148 frames at 29.97 Hz. [Finalization](../src/live/receiver.py) fills clock gaps. Independent decoding found nine loop boundaries with 19 missing frame intervals each. A second, single-boundary trial measured the two gaps directly and produced 1,053 decoded frames from 1,034 timestamps. That accounts for 171 of the 172 extra frames in the longer trial. The remaining one-frame difference was not isolated. The long file's first-to-last span matched the receiver within 0.31 ms. This verifies duration and reopening under paced input. It does not verify frame-for-frame fidelity, physical unplugging or a full practice day.

### Capture ownership at d15728f

On `6ab3af0` one window could close a preview after a peer started recording. The stale discard returned 200 and removed the only MP4. The Session had no Run. Reopening a camera on the same device in the same Session also let an old window replace the new finish line. A normal save produced one Run with one MP4.

The [capture contract](LiveRun.md#capture-commands-across-windows) now covers preview handoff, disconnect and replacement. The [receiver tests](../tests/test_windows_camera.py) hold the transition open and check all nine commands with a stale or missing ID. Each of the 18 requests returned 409 without releasing the active camera. The [Chrome check](../frontend/tests/previewReconnect.browser.mjs) delayed the actual Close request from another window until recording started. It also canceled a discard under stale status. Losing the save response led to one stop and one refreshed Run. A separate simulated failed import retained a long recovery path at 360 pixels.

Both [recordings](IdentityStorage.md#paced-recording-controls) replaced the DirectShow input in separate disposable libraries. In each trial an obsolete Close and a finish edit returned 409, the owner saved once and a second app instance read one identical Run with one playable MP4. The originals retained their hashes. Last status times are earlier than finalization. Comparing file duration to that poll initially failed a 0.65 s tolerance. Instrumenting the receiver at finalization gave 140 timestamps and 140 decoded frames on A, 279 timestamps and 280 decoded frames on B. Both final spans agreed within 0.05 s. This checks short recording integrity, not physical camera behavior.

The final `python dev.py changed --base 6ab3af0` run at `8a7097c` passed in 473.3 seconds. It covered 269 Python tests including the nine-command matrix, 223 Node tests, TypeScript, the production build and all three Chrome fixtures in one run. The staged worker served 104 routes and reopened the saved Session and Run. The native host and installer limitations below remain. Revert the backend and client together. The header is mandatory and the change does not alter the database.

### What was removed

* Live timing creates its entire journal once. Opening an existing journal no longer scans old assignments to issue numbers or synthesizes tracks for old Stints. The old runtime column upgrades and unversioned assignment methods were removed. Interrupted capture still recovers. In a 4,000-Stint control, repeated preparation fell from 30 SQL statements to 9. The progress handler recorded 1,922 and 202 callbacks respectively at 100 SQLite instructions per callback. This measures SQL work only.
* Both Live and recorded moves check the visibility of anonymous targets before editing. A two-client test reproduced a 200 when a stale window tried to assign an unrelated Stint to a now hidden number. The corrected call returns 404. An audited undo still restores its own previous number. The 222-case focused suite passed.
* The editor, result selector and replay picker use the same camera numbers, including positions held by offline sources. An in-flight publication read is canceled before adoption. The shared Stint editor and recording form support correction from the last selected lap. Live undo is scoped to the open review. Recording undo is durable.
* The preview, frame and overhead image routes reuse the recording dependency. A cached preview range read resolves the recording once. The mutable editor still needs its full result. Saved summaries and one-lap reads use separate projections. The complete offline snapshot API remains covered by offline and export checks.

The production inventory at `c58df3d` is 19,121 Python lines, 27,974 TS and TSX lines and 2,742 standalone JS lines. Total core and client code grew from 47,605 to 49,837 lines (+2,232). CSS fell from 10,227 to 10,094 and standalone HTML from 22 to zero. Across both production trees Git reports 5,826 inserted and 3,749 deleted lines. This includes moved and reformatted code. It does not measure the amount of retired logic. The new Run selection, recovery, directory, replay and in-place correction features still outweigh deletions.

### Client cleanup at b5f55a5

* The review no longer scans every observed frame and fits an affine map. The workbench and review share the calibrated projection. QA checked a synthetic 6 × 3.2 m floor with a manual anchor and two grid controls against the Python viewport. The largest single-axis corner error in the manual workbench case fell from 3,206.84 pixels to below 0.001 pixel. Both grid controls stayed below 0.001 pixel. These are coordinate checks, not a camera accuracy estimate.
* The [workbench controls](../frontend/src/analysis/workbench/report.ts) now send editor and home actions directly. The comparison saves and opens the same camera frame, pausing once. Overview reads only the selected car's speed. Replay still reads all visible cars. The [navigation tests](../frontend/tests/lapComparison.test.mjs) cover rejected comparison, bookmarking, editor entry and sample reads. Removed 54 unused translation keys and one duplicate match. The editor still exposes All tools and the offline report uses the shared chart code.
* Relative to `87e0239`, eight production client files gained 64 lines and lost 204. Of the net 140 removed, 80 were projection or control logic and 60 were localization. Relative to `38e0ac2`, Python, TS, TSX and JS under `src` and `frontend/src` total 49,697 lines, up 2,092. Git with rename detection off reports 5,736 insertions and 3,644 deletions, including moves. Existing files grew by 727 lines, 17 added files contain 1,478 lines and the retired saved-session module contained 113. CSS and HTML are separate. Tests, generated output and packaging are excluded.

Both recording fixtures completed 20 exits and reopens on `b5f55a5` using their saved observations. Car IDs, lap counts, assignments, frame 80 and the single calibration write matched the baseline. Both retained two video objects at every checkpoint. A second run compared the two client transforms against every observed sample with a projected position. The largest single-axis differences from the server were 0.000782 pixel over 1,340 samples on A and 0.000778 pixel over 1,060 samples on B. This checks projection consistency with the returned coordinates. It does not establish real-world position accuracy or rerun tracking.

The integrated client check passed 223 Node tests, TypeScript, production bundling and all Chrome exercises in 353.9 seconds. All 754 Python tests in the 68 modules other than the blocked Windows upgrade module passed in 697.9 seconds. The separate installer result is documented [below](#desktop-and-test-coverage).

Two additional sets of five Chrome contexts used the same 2,000-Run fixture. Median times for first Run, report, return and reopen were 532.1 / 204.5 / 64.3 / 80.4 ms and 524.5 / 213.8 / 65.9 / 73.2 ms. The pooled medians were 530.15 / 206.65 / 65.1 / 78.1 ms. The first three operations improved over `38e0ac2`. Reopen crossed the 76.8 ms baseline in opposite directions across the two sets. There is no consistent reopen improvement.

### Client checks at c58df3d

The same [2,000-Run measurement](#client-measurements) used five fresh Chrome 159 contexts and a fixed device response. Catalogue bodies were 24,952 bytes at both entry and return, down from 590,092 bytes at the baseline. These are isolated fixture measurements. The final build opened a measured report and returned more slowly than the intermediate candidate, while both remained faster than the baseline.

| Median | 38e0ac2 | 85ef227 | c58df3d |
| --- | ---: | ---: | ---: |
| First Run enabled | 1,268.5 ms | 522.3 ms | 487.9 ms |
| First measured report | 482.8 ms | 199.4 ms | 220.3 ms |
| Return to the Run | 850.2 ms | 53.3 ms | 64.6 ms |
| Reopen report | 76.8 ms | 67.6 ms | 62.5 ms |
| Sampled peak JS heap | 10.36 MiB | 7.19 MiB | 6.86 MiB |

[Both recordings](#recording-replay) repeated 20 exits and reopens each with their saved observations. The checks retained car and lap data, returned to frame 80, advanced exactly once per keystroke and left no active player on exit. Two video objects remained reachable at each checkpoint. After collection, sampled heaps went from 4.81 to 6.03 MB and 4.72 to 5.93 MB. This is a bounded player count over 20 transitions. A longer memory plateau is unproven. Boundary cancellation, undo, one intentional save per library and reopening matched the earlier reference. The checks did not rerun the detector or retrain ReID.

The final build passed 221 Node tests, TypeScript, the production build and all Chrome exercises. They include a simulated 1,001-lap journal, Chinese and English, a 360-pixel window, delayed adoption, a canceled stale read, two clients, review and undo. In the 20 Hz fixture a known two-second offset moved paused frame 223 to 183. An unknown offset exposed the independent range from 0 to 389. Camera changes sent no adoption writes. The 17 backend modules selected for the last media changes passed 221 tests.

### Recovery and simulated input

The [journal exercise](../tests/practice_benchmark.py) used 100 Runs per library, each with six minutes of generated observations at 20 Hz per car. Two cars produced 1,440,000 positions and six cars produced 4,320,000. Both online copies retained all 30 additional commits, passed integrity checks and reopened twice with matching history. These represent ten hours of timestamps per library. They were generated in accelerated time.

The [pressure exercise](../tests/practice_pressure.py) used the [two paced recordings](IdentityStorage.md#paced-recording-controls) at a 15-second checkpoint, with the local FFmpeg receiver, continuous MP4 writing and the same marks for each pair. A separate control with the Python sources from `38e0ac2` on this machine matched the input clock, committed-prefix digest, full timing evidence and decoded frame counts on both clips.

| Recording | Received frames | Positions | Laps | Stints | Positions / laps after writer timeout |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 901 | 5,614 | 16 | 11 | 2,682 / 5 |
| B | 1,800 | 5,800 | 0 | 28 | 3,582 / 0 |

A 1.5-second lock preserved all measurements and decoded frames. A 4.5-second lock caused one failed write per clip. Reopening recovered the committed prefix exactly and marked the Run interrupted. B has no completed lap under this finish line and does not validate lap accuracy. The earlier historical B count used a different comparison point.

### Desktop and test coverage

A temporary copy of the Windows 0.4.18 Python, ONNX and model directories ran the current staged engine and web assets. The packaged entry check found 104 routes and the offline detector. A cold process served the app and created a Session and Run. A second process reopened that exact Session and Run in a disposable library. No installed program files or existing library were modified. This does not exercise the native WebView window or a newly built installer.

The broad check started before the final fixes. It passed 753 of 754 Python tests. Windows Application Control blocked the temporary upgrade test executable with WinError 4551. Running the unchanged upgrade test alone passed once. A later check of the Windows changes passed eight tests and hit the same block in the upgrade test. This is an outstanding verification gap. DirectShow and Windows device enumeration found no available video input. Physical capture, unplugging a device, extended hardware operation and a macOS package remain unverified.

The Windows portable host in `6228398` keeps its browser profile and diagnostic log beside its own library. A locally compiled review host opened an empty Session list in WebView2 with the `87e0239` web assets. The first launch request had resolved to the installed 0.4.18 executable, which Windows blocked. Its warning prevented interaction with the review window. No security settings were changed. The packaged worker check was repeated with `b5f55a5` and reopened the exact saved Session and Run. A worker restart does not verify the native window workflow.

## Reorganization review at 85ef227

The architecture, product and code quality reviews used the same local commit. The coordinator verified the following cases against the application in disposable libraries. These are failure reproductions. A passing test for ordinary adoption does not cover them.

| Scenario | Observed | Required result |
| --- | --- | --- |
| Hold a SQLite writer during the first online result read for the single-source Evening Run in [the mixed fixture](../tests/mixed_run_fixture.py). Release it and read again in the same process. | Both reads returned 200 with two laps and one measurement call. The Run marked the source adopted and required no review. Session standings returned zero entries and listed the Run as pending. | Recover the projection once, including after restart. Keep the two screens consistent throughout recovery. |
| Create a named car for track 7 in a fresh [recording-only Session](../tests/test_recording_assignments.py). Read the identity summary and directory. | The assignment returned a Vehicle ID and number 1. The library reported zero cars and an empty directory. | The same car is visible, editable and available for reuse without first starting Live timing. |
| Replace the selected generation's alias object in the disposable library with an empty JSON array. | A previously readable board raised an AttributeError in the index reader. | Preserve lap totals and isolate the damaged label. |
| In Chrome, hold the adoption request for the side view. Return to the Session and expand its dashboard. Release the request. | The write returned 200. The server showed 8.001 and 8.749 seconds. The open dashboard still showed 3.000 and 4.000 seconds after 1.3 seconds. | Keep navigation safe while saving and invalidate the correct Session. A conflicting write must preserve the selected lap and show the error. |
| Split the side recording into two non-overlapping fragments at frame 185 and assign both to Five. Switch to Live, return to the side view and return 503 for the assignment read. | Chrome showed one car on success and two raw fragments during the outage. The warning was hidden inside the closed assignment panel. Adoption remained enabled. | Display unknown identity state explicitly. Avoid splitting confirmed vehicles during a temporary outage. |
| Change the calibration width from a second client and request the report, limits and overhead with the earlier setup token. | The report and a stale save returned 409. Both projection endpoints returned 200 without a setup token. | Apply the same revision guard before and after slow rendering. Reject stale previews before display. |

### Recovery and client checks

Through `4a0dacb`, the [mixed fixture](../tests/test_run_reorganization.py) verifies publication recovery on a warm cache hit and after reopening without the media. The adopted source and Session standings share readiness. A damaged alias preserves lap totals. A changed calibration cannot republish an old display name. [Recording assignments](../tests/test_recording_assignments.py) cover the directory without Live timing. The focused backend run covered 88 cases across six modules.

The full Chrome exercise at `77e0d9e` passed, including two windows, delayed adoption, conflicting assignments, pending publication, stale previews and recording-only identities. The production build and 221 frontend tests passed after removing 205 net lines of unused styles. The [two-window exercise](../frontend/tests/mixedRun.browser.mjs) also passed with an expired setup on the first summary read. Reload reads a new Run index. Retrying a transient failure keeps the same revision.

On the 390-frame mixed fixture, the original full saved report was 167,814 bytes. The initial two-lap summary was 415 bytes with no assignments. The first selected lap added 16,262 bytes. Opening the assignment editor separately requested 388 bytes. These are uncompressed HTTP bodies for one fixture. The server still decodes the saved result to extract a lap. The smaller response does not establish a server CPU improvement.

At `77e0d9e`, Python, TypeScript, TSX and standalone JavaScript under the two production trees totaled 49,626 lines versus 47,605 at `38e0ac2`. This is a net increase of 2,021 lines. CSS is tracked separately. The retired iframe, duplicate write guards and full saved-report client no longer run. The complete offline result is still exercised by recovery and export tests.

### Client measurements

The [baseline](ProjectChecklist.md#application-reorganization) and candidate used 100 Sessions with 20 Runs each, the same measured oval and a fixed device response. Five Chrome 159 contexts at 1366 by 768 shared a local server. The candidate used the mounted analysis root for the same two visible lap controls. The catalogue response was 24,952 bytes on entry and return. Machine load varied between runs. These measurements describe the synthetic fixture only.

| Median | 38e0ac2 | 85ef227 |
| --- | ---: | ---: |
| First Run enabled | 1,268.5 ms | 522.3 ms |
| First measured report | 482.8 ms | 199.4 ms |
| Return to the Run | 850.2 ms | 53.3 ms |
| Reopen report | 76.8 ms | 67.6 ms |
| Sampled peak JS heap | 10.36 MiB | 7.19 MiB |

A separate paired check isolated loading the editor views before mounting. Eight alternating pairs in one Chrome process improved the median first open from 478.3 to 227.9 ms. No initial page fetched the editor or analysis desk. The two comparisons use different baselines and must not be added together.

Across tracked production sources, Python grew from 18,561 to 18,993 lines, TS and TSX from 26,881 to 27,556 and standalone JS from 2,163 to 2,742. This counts physical lines under `src` and `frontend/src` and excludes tests, styles and markup. Review duplicate owners and branching separately from line count.

### Recording replay

Both local recordings used their original media with existing observations for cars 4 and 5, and 14 and 17. Each completed 20 report exits and reopens. Every right arrow advanced frame 80 to frame 81 once. Each exit removed active media from the document. Two weakly referenced video elements remained reachable after collection at every checkpoint. Sampled heap after collection grew from 4.79 to 6.01 MB and from 4.69 to 5.93 MB respectively. This establishes bounded player counts over 20 cycles. It does not establish a long-term memory plateau.

For each recording, opening the vehicle assignment panel and returning preserved frame 80. Checked car names, sample counts, lap counts, boundary drag cancellation, undo, one calibration write and reopened geometry against the earlier reference. This did not run new detection, train ReID or exercise physical camera hardware.

### Verification scope

At `85ef227`, `dev.py browser` passed the Chrome exercises, including the mixed Run in two windows. The production build and all 219 frontend tests passed. The build warned that GridInspector has both static and dynamic imports. The Python discovery run executed 743 tests, including the Windows upgrade check in a disposable installation. Two timing tests failed because the new index required a car name. In `67c8edf`, unnamed tracks use their local track label. The 44 tests in `test_session_laps`, `test_run_reorganization`, `test_recording_assignments` and `test_offline_report` then passed, including both failures and an added standings assertion. This was a focused retest. Repeat full verification on the integrated candidate.

## Recording checks

The local replay used temporary catalogues and the original video clocks. The automatic timing path processed every frame with photo storage, all-car admission and a finite finish from (490, 495) to (490, 715) in 1280 by 720 pixels. Recording A used the existing track polygon and B used the full frame. No video or photo was added to the repository.

| Recording | Frames | Stints | Photos | Completed laps | Undo before / after |
| --- | ---: | ---: | ---: | ---: | --- |
| A, 4wj4kQbuIjo | 901 | 11 | 11 | 16 | incomplete / restored |
| B, bsX6aDoGSkA | 1,800 | 30 | 30 | 0 | incomplete / restored |

For each recording, the sorted observed car IDs and boxes matched the baseline on every frame. Stint number assignments, start and last-seen times, close reasons, review flags and every lap record matched. Moving a non-overlapping Stint preserved its measurements. Undo restored the vehicle, review flag, training status and laps. The audit log retained both edits. B provides no positive lap-time check with this finish.

Separate manual live and offline comparisons used the same two selection boxes before and after extracting the tracker factory. A used cars 4 and 5 in frames 330 through 480. B used cars 16 and 17 in frames 650 through 800. All four result payloads matched exactly. A exercised TrafficTracker and B exercised JointTracker.

For the library suggestion check, five earlier views per car were used for training. Later crops gave 35 agreements, 5 disagreements and 18 abstentions on A, and 32 agreements, 1 disagreement and 30 abstentions on B. The reference IDs came from earlier tracking. These figures cannot establish real identity accuracy or an improvement after occlusion. A suggestion still requires user approval.

## Tracker adapters

The comparison against `3254dd0` used Windows CPU tracking with two OpenCV threads. Both the recorded worker and the manual live tracker used the original selection boxes listed above. For live tracking, sample the preceding frames every 25 frames for the background and use the finish above. For the worker, enable appearance learning and disable RF-DETR and bidirectional refinement. Run the original 151-frame windows, then repeat through the last decoded frame. OpenCV reported 919 and 2,044 frames, while sequential decoding yielded 901 and 1,800. The end frames below are inclusive. As a negative control, requesting each reported range made the worker stop during background sampling at frame 901 on A and frame 1,800 on B. The adapter runs below use the verified endpoints. The [visible frame check](#visible-recording-frames) below addresses that failure.

| Recording | Engine | Source frames | Live observed samples by car | Offline observed samples by car | Offline ReID events by car | Manual laps by car |
| --- | --- | --- | --- | --- | --- | --- |
| A, cars 4 and 5 | Traffic | 330–900 | 561, 567 | 547, 499 | 2, 2 | 2, 2 |
| B, cars 16 and 17 | Joint | 650–1799 | 955, 1,099 | 992, 938 | 3, 3 | 1, 2 |

All eight before/after pairs matched. Checks covered complete tracks and association statistics, manual overlay positions, lap records computed at the end of each window, CSV and JSON export hashes and both OpenAPI schemas. On the extended runs the live recovery helper held a body on 177 frames of A and 63 of B, with identical frame and car assignments. The manual lap counts apply to the chosen cars and windows. The automatic timing comparison above uses a different pipeline. No independent labels establish that any recovered identity was correct.

The [adapter tests](../tests/test_tracker_adapters.py) exercise all four engines. A separate microbenchmark using stub engines measured 1.09–1.99 microseconds per update across the candidate cases and 1.23–2.14 on the baseline over five runs of 10,000 updates. These overlapping timings measure adapter overhead only. A synthetic moving car reproduced an indexing error when the live tracker tried to restore motion with only three positions at 15 or 20 fps. It now waits for four, and the 30 fps control still waits for five. Invalid backend responses with the wrong row count fail explicitly. A delayed motion confirmation cannot overwrite a measured point. Coverage uses simulated input and recordings. Physical cameras remain unverified.

Revert the adapter change as a unit to restore the previous worker and live interfaces. No stored results require migration. The previous version can fail during low frame rate recovery.

## Visible recording frames

On Windows CPU, the default tracking request at `f5cc38d` stopped at 1% while sampling the background. OpenCV included samples hidden by MP4 edits. The [shared probe](../src/core/video_frames.py) now checks the reported endpoint of MP4 and MOV recordings. When it fails, a shorter range requires a clean FFmpeg decode, a matching original packet count when ignoring edits, and OpenCV confirmation of the last visible frame and the following end of stream. Ordinary clips skip both FFmpeg passes. Only verified probes enter the bounded cache, keyed by file version.

| Original | Reported frames | Visible frames | Default analysis from the saved selection | Reimported Run from frame zero |
| --- | ---: | ---: | --- | --- |
| A | 919 | 901 | F330–900, cars 4 and 5 | F0–900, 901 samples per selection |
| B | 2,044 | 1,800 | F650–1799, cars 16 and 17 | F0–1799, 1,800 samples per selection |

The earlier worker with a manually verified endpoint served as the control for each existing recording. The new default run matched all sample data, association statistics, CSV bytes and the legacy OpenAPI schema. Raw tracks and JSON exports matched after excluding only the corrected video frame count and duration. Source bytes were unchanged. Both old default views and new Run links exposed the visible endpoint. A second pass through each new link with bidirectional recovery enabled finished successfully. Both preview counts matched.

Separate fresh uploads used two moving regions in the first frame to test indexing. The first box origins were (779, 271) and (419, 158) on A and (612, 305) and (256, 298) on B. Each Run returned consecutive frame numbers through the last visible picture. Cancelling a subsequent job preserved the previous result byte for byte. These checks make no claim about vehicle identity. A synthetic clip with a timestamp gap also exposed an extra duplicated picture. Conversion and preview now both output the original 59 pictures.

[Media regressions](../tests/test_video_frames.py) cover truncated data, missing tools, interrupted probes, recovery with a mock detector, cache invalidation and resuming an older result. [Run tests](../tests/test_activity_api.py) cover saved bounds, explicit cuts and retries. Opening a Run preserves the linked range in the catalogue. The editor limits new work to available frames. If an explicit saved end is unavailable, a new request must supply a valid end. Previously saved shorter results remain readable.

A missing or failing FFmpeg probe leaves the reported count in place. Full analysis may still fail in that case. Each FFmpeg pass has a 90-second limit. Job cancellation reaps a running probe, but an in-progress native OpenCV call must return first. Revert the media change as a unit to restore the previous behaviour. The original catalogue needs no migration. Older builds may reject recovery on results using corrected counts.

## Regression and scale checks

* `python dev.py changed` passed 424 Python tests, 100 frontend tests, the production build and both Chrome exercises. This included the disposable Windows upgrade test. Camera exercises used simulated input with real FFmpeg. No hardware endurance or macOS test was performed.
* A separate Chrome run missed the 500 ms camera retry message. The test now holds the next successful simulated response until the message appears. `python -B tests/activity_browser_fixture.py` passed again, including confirmation, drag, undo and reload.
* [Boundary tests](../tests/test_review_boundaries.py) cover crossing, manual reordering, CSV equality after failed rendering, damaged clips, retry, trash and capture admission. [Web service tests](../tests/test_web_services.py) cover concurrent scans and failure cleanup. [Identity tests](../tests/test_vehicle_library.py) check training order and stale edits.
* With one identity per Stint, Chrome counted 17 elements in the collapsed library for both 250 and 1,000 Stints, down from 72,287 at 250. The initial page requested only the summary. Opening history created zero selector options. Opening one row created 251 or 1,001 options respectively. Closing history returned to 17 elements. The expanded library still loads the full visible history and can run ReID on pending photos.

Local replay scripts and outputs are in the ignored `local_data` directory. The recording probes are `revtrial.py`, `revfactory.py` and `holdfeedback.py`. The scale probe is `revdom.py` with `STINT_COUNT` set to 250 or 1000. For recovery stop capture, back up the entire closed library, and revert the two stages in reverse order. Keep the original video files and the database.

## Frame selection

[Workspace](../frontend/src/Workspace.tsx) asks before discarding a range or changing frames and commits the result. [Selection](../frontend/src/analysis/selection.ts) now computes the box and delegates identity, duplicate checks and redraws to the existing placement helper. Choosing a detection leaves the redraw target alone. Only the first correction on the same frame can inherit the previous name.

An independent comparison with `9897ac7` matched all 3,456 inputs, including edge clicks and small images. The 148 frontend tests, production build and three Chrome fixtures passed with FFmpeg 9.0.2. With FFmpeg 7.1 the replay fixture exposed a separate preview timing failure before selection. Revert the workspace and selection changes together to restore the inline calculation.

## Replay preparation

Compared with `73f227d`, [replay preparation](../frontend/src/analysis/workbench/session.ts) now indexes observed samples by reference. The isolated Node 24 benchmark used six cars at 60 fps, one lap per 600 frames and 90% observed frames. Times are medians of 11 warmed runs. Additional retained heap uses five measurements after garbage collection and excludes the input. The previous client rebuilt the same arrays on return from editing.

| Frames per car | Previous build | First preparation | Return from editor | Additional heap before / after |
| ---: | ---: | ---: | ---: | ---: |
| 18,000 | 7.74 ms | 3.31 ms | 1.09 ms | 22.35 / 0.85 MiB |
| 54,000 | 20.18 ms | 10.83 ms | 3.20 ms | 67.05 / 2.54 MiB |

The comparison reconstructed all eleven previous fields across 432,000 frame slots including gaps. A separate comparison matched 500 reports across corrections, calibration, changed clocks and empty results. The remaining index still needs one slot per source frame per car. These measurements exclude decoding, network and page rendering.

With temporary copies of recordings A and B from [Recording checks](#recording-checks), Chrome replayed saved boxes for cars 4 and 5 on A and 14 and 17 on B. Six frames per recording covered the ends of the saved range and four points with both cars visible. All 36 full-camera and focus canvas hashes matched the previous build. Neither client issued a write. This used existing detections. On the measured oval fixture all 42 track and G-circle images matched, including speed and acceleration colors. Playback matched at 241 ticks per rate across four rates.

The [desk fixture](../frontend/tests/runDesk.mjs) kept the selected laps and frame across an editor visit without another results request. [Finish removal](../frontend/tests/limits.browser.mjs) cleared the visible laps after a failed refresh and retry. The [index tests](../frontend/tests/workbench.test.mjs), 155 frontend tests in total, production build and three Chrome exercises passed. For rollback revert the adapter, iframe consumers, recorded trace and color helpers together. Saved reports require no conversion.

## Recording job recovery

The [activity tests](../frontend/tests/activity.test.mjs) cover multiple views, clips sharing a file, data-only Runs and queue order. The [Chrome fixture](../frontend/tests/runDesk.mjs) returned the original asset ID for a linked view. The editor rejected the mismatch before requesting results. Reloading with valid metadata opened the correct report and resumed polling. A separate Chrome check queued a raw asset, an unavailable link and a valid link. Only the third job and its view were requested after discovery.

With 1,000 synthetic Sessions and 5,000 links, recovery formatted four labels for the matching Session and zero when no job matched. This measures label construction only. The production build, 152 frontend tests and all three Chrome fixtures passed. To roll back, revert the editor state, activity choices and report selector together. No catalogue migration is needed.

## Run data and recovery

The [Run read model](Architecture.md#reading-a-run-on-the-development-branch) replaces a recording key passed in place of a timing endpoint. Compared with `418f0fb`, an independent check matched 100 timing summaries, 100 recordings and 2,100 sparse traces. The row tests check a data-only Run, changed ownership, separate views and fractional recording times. The domain suite, split-view API test, practice video and live review suites passed 24 tests.

In Chrome, a simulated live Run returned 1,500 laps across three full pages and an empty final page. The driver selected the last lap and stopped timing. A failure after the first 500 laps left all 1,500 visible. The refresh requested cursors 0, 500, 500, 1000 and 1500. After reassignment the selection moved from Green lap 1,500 to Blue lap 1,000 while the trace request count stayed at one. With the old client the first page temporarily replaced all 1,500 rows and the selection retained its previous label.

The [dashboard fixture](../frontend/tests/runDashboard.mjs) opens a saved Run before the camera check returns a different Session. Closing the recovered camera returns to the second Session without querying the first Run there. The production build, 152 frontend tests and all three Chrome fixtures passed. Revert the source adapters and all three callers together. No storage or server changes are required.

## Session list and return navigation

At `99d07d2`, opening a linked report and returning discarded the Session filter. Opening Run timing kept it. Both now use the same in-memory [filter](Architecture.md#returning-to-a-session). Returning from the editor still read activities, events, track library, camera status and the selected Session's identity summary in the desktop fixture. Typing made no requests.

Two separate Chrome profiles measured input handling through a forced layout read. They exclude paint and network time.

* **Many Sessions.** At 1366 × 768, 1,000 synthetic Sessions had names from `Morning 0001` to `Morning 1000` and alternating track names. The order was baseline, candidate, candidate, baseline. Typing `M`, `Mo`, `Mor`, `Morn`, `Morning` kept every row. Median time across ten inputs per build fell from 31 to 2 ms. Clearing `Morning 0999` rebuilt 999 rows and took 80 and 88 ms before, 59 and 58 ms after. Every desktop control stayed within half a CSS pixel of its original bounds. The list went from 7,006 descendant elements to 6,005 on desktop and 1,005 at 360 px. The phone still offers all 1,000 options.
* **Many Runs.** With two Sessions, the selected Session had 1, 500 and then 1 Run. The additional Runs were empty. Median times over ten inputs per stage changed from 1.5, 17.1 and 1.15 ms to 1.0, 0.7 and 0.7 ms. Three inputs with 500 Runs still took 8.3 to 8.6 ms. The workspace rebound its drag handler ten times per stage before the change and zero times after.

The [resize exercise](../frontend/tests/sessionRail.browser.mjs) covers 680 and 681 px, draft focus, selection outside the filter and saving a renamed Session. The [activity exercise](../frontend/tests/runActivities.mjs) opens a report with two linked views and checks the filter on return. Separate Chrome checks covered Chinese labels, keyboard selection, the track library and switching simulated web accounts. On [recordings A and B](#recording-checks), both returns restored the selected Session and exact query. At six positions per recording, all 36 camera and car focus hashes matched the baseline using saved detections. The browser sent no writes.

The desktop list still mounts all matches. Clearing a narrow filter can exceed one frame. Phone widths used desktop Chrome. Revert Studio, ActivityWorkspace, SessionRail, sessionSearch and the associated CSS together. No persisted data changed.

## Short clip on a long recording

On `c71c42c`, [frameIndex](../frontend/src/analysis/workbench/session.ts) allocates a full source-length array per car. Create 1,800 observed samples per car for eight cars. Compare a 30-second recording at 60 FPS with the final 30 seconds of a three-hour recording at the same frame rate. Keep the observations and resulting indices alive, collect garbage before and after indexing and compare Node heap use. Across five separate processes the median increase was 202,864 bytes for the short source and 40,673,592 bytes for the long source. The latter allocated 5,184,000 slots to address 14,400 samples. This isolates index storage from the browser and decoder.

Repeated in Chrome 159 on Windows against `17f07ee`. Each cell below gives the median of five fresh pages after warmup. Keep the input samples alive and measure the additional heap retained by all eight indices after garbage collection. Times cover index construction. These synthetic measurements exclude source data, decoding and rendering. Small heap differences are noisy.

| Eight cars at 60 FPS | Previous extra heap | Current extra heap | Previous time | Current time |
| --- | ---: | ---: | ---: | ---: |
| Continuous 30 seconds | 58,332 B | 1,340 B | 0.6 ms | 0.5 ms |
| Last 30 seconds of three hours | 20,737,096 B | 1,340 B | 25.9 ms | 0.4 ms |
| First and last 15 seconds of three hours with missed observations | 20,737,072 B | 63,964 B | 25.2 ms | 0.7 ms |

Five separate Node runs with a drawing stub showed the cost of each access pattern. For the split recording, median trace generation fell from 16.06 to 0.17 ms, chart drawing from 73.32 to 0.66 ms and trails from 92.57 to 0.84 ms. For 10,800 consecutive samples per car, 14,400 random seeks took 1.02 ms against 0.49 ms previously and full traces took 1.17 ms against 0.84 ms. These timings measure code paths in isolation.

Independent comparisons matched the previous drawing operations, trace points and timing on 240 generated clips, plus 8,520 dense G sampling cases. On [recordings A and B](#recording-checks), all 36 camera and focus hashes matched at six positions per recording. JSON and CSV exports matched byte for byte. Reopening without the media kept both saved reports readable without writes or media requests. These checks used saved detections. All 169 frontend tests, the production build and three Chrome exercises passed.

To roll back, revert the recording adapter, replay helpers, consumers and their tests together and rebuild the frontend. Stored data is unchanged.

## Reopening a measured report

At `c71c42c`, even an unchanged report repeated measurement and JSON serialization on every visit. The [reopen tests](../tests/test_report_reopen.py) counted one extra measurement in all four combinations of online or offline and calibrated or uncalibrated. Repeating each read now skips both steps. Storage tests check owner and parent identity, separate online and offline entries, replacement and eviction by count and bytes.

Use the [390-frame oval](../tests/browser_fixture.py) with two laps. Prepare the alignment and offline geometry once and copy the same library with timestamps preserved. Compare desktop TestClient GETs in baseline, candidate, candidate, baseline order. Start a fresh app for each mode, discard the initial read and two warm-ups, then measure 12 requests per block. Delete the video in the disposable copy before the offline block. The uncalibrated variant omits the calibration and timing files. Times are medians in milliseconds over 24 reads per version. They exclude client JSON parsing. Run the measurements after the other checks finish.

| Repeated GET | Baseline | Updated |
| --- | ---: | ---: |
| Calibrated online | 41.37 | 6.51 |
| Calibrated offline | 31.27 | 5.98 |
| Uncalibrated online | 9.60 | 5.55 |
| Uncalibrated offline | 10.81 | 5.32 |

For the calibrated online baseline, measurement took 17.30 ms, plane setup 1.44 ms, rendering 4.04 ms, geometry persistence 0.78 ms and JSON serialization 5.64 ms. Offline measurement took 16.94 ms, loading geometry 1.26 ms and serialization 5.24 ms. These are separate medians. The updated warm reads made no calls to these stages. All four response bodies matched byte for byte and the working files kept the same sizes and modification times.

The first request pays for input checks and cache admission. With the same prepared files and a fresh app for each of 12 reads per version, the median went from 46.02 to 46.62 ms online and from 32.68 to 33.52 ms offline. This excludes starting the app and preparing geometry for a new recording.

In Chrome at 1366 × 768, press Enter on the report and return with the keyboard. Record from the button click to the animation frame after the analysis back button or the first offline summary row has visible dimensions. Exclude two visits per block and measure eight in the same four-block order. Both lap records and return focus were checked on every visit. The online median went from 92.05 to 56.50 ms and the offline median from 59.40 to 29.20 ms over 16 visits per version. This measures control readiness. It does not wait for a decoded video frame.

On [recordings A and B](#recording-checks), replay saved observations and compare six positions in three views per recording. All 36 image hashes, results and JSON and CSV exports matched. Reopening from the keyboard preserved the selected Run and source headers. With the original video moved out of each disposable library, two visits to each saved report at 360 × 800 preserved all 1,340 and 1,060 samples respectively. There were no media, live timing or write requests in these offline visits. Windows logged connection resets during preview teardown.

During development, changing a car name and undoing it during measurement could retain the temporary name. Replacing the saved projection during serialization could also prevent a later online read from repairing it. Both reproductions now pass. Other checks cover edits with unchanged size and timestamp, Trash, recalibration, a missing preview, a failed render, truncated alignment and damaged calibration. A broken alignment is rebuilt from the recording. Invalid calibration returns 409 and leaves the file intact.

For the Windows concurrency check, run separate desktop TestClient threads for 28 online and 28 offline reads while a third thread alternates 30 car names. An early baseline run lost one rename to WinError 5. An early cache implementation lost three. Track reads and fingerprints now share the publication lock with renames. Parsing, measurement, serialization and rendering run outside it. A temporary Windows sharing failure retries only replacement of the staged JSON. Six independent runs passed all 336 reads and 180 renames with the final name in both views. A persistent failure test verifies the previous file stays intact.

`python dev.py changed` passed 680 of 681 Python tests, 160 frontend tests and the production build. Windows Application Control blocked execution of the temporary installer test with WinError 4551, including on an isolated rerun. All three Chrome exercises passed separately. After the Windows concurrency fix, 163 targeted Python tests passed and both recording checks passed again online and offline.

Restart the server to discard all entries. Reverting this change needs no conversion. The cache is local to one process and never caches a failed response. Large responses beyond the byte budget continue to use the normal measurement path.

## Track boundary dragging

At `9f16cbb`, Escape during a drag discarded the entire unsaved outline. Losing pointer capture over the map could start an exclusion, and Chrome cancelled long touch drags to scroll. [DriveMask](../frontend/src/calibration/DriveMask.tsx) now shares [point dragging](../frontend/src/calibration/usePointDrag.ts) with the other five editors and practice views. It maps release positions through the SVG transform to floor metres. Pixel editors retain relative movement. The three production files gained 62 lines and lost 70.

A valid release makes one undo step. Escape, focus loss, lost capture, pointer cancellation and release in the gutters leave the prior shape intact. Repeated Escape keydowns no longer dismiss the editor. A fresh Escape closes it. While a point is held, keyboard users cannot clear the underlying outline or remove a hole. Single-finger drags on the map move handles while they are visible. The rest of the dialog remains scrollable. The map allows pinch zoom, and an empty or unfinished outline allows scrolling.

The [Chrome exercise](../frontend/tests/manualLimits.browser.mjs) checks pointer placement, held Escape, real capture loss, touch movement, undo and request counts. Separate desktop and narrow probes covered blur, touch cancellation, mixed keyboard input, a triangular hole, the grid overlay and the scale lesson. Touch was emulated in Chrome. No physical touchscreen was tested.

Both original MP4s ran in isolated catalogues using existing boxes. A included cars 4 and 5, B included 14 and 17. A four-point outline with one exclusion was dragged, undone, dragged again and saved once. Before and after data matched byte for byte for the full request body, persisted mask, handle positions, names, IDs and sample and lap counts. The new build retained the draft when Escape interrupted a drag both before saving and after reopening. The coordinate check used the actual limits projection and image bounds after the exclusion controls appeared. B's report crop differs from the editor crop. Neither test ran new inference.

Two separate issues remain. Dragging a point across the opposite edge can still submit an invalid outline. The server rejects it with HTTP 422 and the UI shows a generic validation error. One Undo restores the earlier outline. The closed-outline instructions also remain in English in Chinese mode. Removing the last exclusion by keyboard can leave focus on the document body, so Ctrl+Z misses the editor. Both cases are recorded for follow-up.

The main worktree passed `python dev.py changed` with 205 frontend tests, TypeScript, the production build and all three Chrome exercises. `python -m unittest test_drivable` passed five backend tests. An isolated run initially served an earlier build because the embedded Python runtime points at the main checkout. The focused checks and recordings used an explicit frontend directory. All 34 output files matched the fresh main worktree build. To roll back, revert this commit and rebuild the client. No data changes are needed.

## Calibration editor dialogs

At `c905d10`, pressing Escape in Preview fit also closed TileEditor and discarded unsaved intersections. The preview is a React child even though its native dialog is rendered through a portal. The [inspection dialog](../frontend/src/calibration/GridInspector.tsx) now consumes the cancel event. TileEditor restores focus to Preview fit after inspection because the pending lookup temporarily disables that button. The next Escape closes the editor.

useCalibrationDialog owns the native dialog lifetime, save progress and local error. It accepts the typed draft and its writer, including synchronous changes inside a preview. DriveMask, OverheadFinish, GridInspector and TileFit still own geometry, validation and cancellation rules. Across the four files and the new hook, production code fell from 1,956 to 1,925 lines. A TypeScript syntax walk counted 38 to 32 state hooks, nine to seven effects and seven to four try statements. Maximum nesting of if, conditional expressions and try statements stayed at three.

The [grid regression](../frontend/tests/gridPreview.browser.mjs) supplied 16 marks in the oval metadata and used the real inspection service. The old build lost the edit from column 4 to 5. The candidate kept it, returned focus to Preview fit and closed on the second Escape without a PUT. Independent desktop and narrow Chrome probes also covered delayed inspection, dragging, Keep changes and a rejected outer save. [Dialog save checks](../frontend/tests/setupRead.browser.mjs) held limits and finish requests, tried Escape and Enter, returned a 503 and retried the identical draft against the server. A separate fit check retained the edited column and closed on successful retry. After a failed write the user must focus the save button again for keyboard retry.

The two MP4 checks used temporary catalogues and saved boxes for A (cars 4 and 5) and B (14 and 17). Each edited four outer points and removed the finish, holding each first write through Escape, injecting a 503 and verifying one successful retry and a fresh read. The original and candidate JSON matched byte for byte for request bodies, saved masks, finish lines, car IDs, names and sample and lap counts. The first comparison caught a different plane key because the temporary copies had different modification times. Preserving the MP4 timestamps kept the full key comparison intact. B exceeded the 40-second refresh wait on both parallel runs and passed sequentially with a 90-second allowance. This exercise used no new tracking or ReID inference.

`python dev.py changed` passed 205 frontend tests, TypeScript, the production build and all three Chrome exercises. Additional Chrome probes confirmed that pending tile detection blocks Escape and that Escape during a new finish stroke cancels just the stroke. A separate existing problem remains in both builds. Escape while dragging a boundary handle closes the whole limits editor and loses its unsaved shape. To revert the dialog changes, revert this commit and rebuild the client. No saved data changes are required.

## Workspace feedback

At `c9a87b5`, clicking Choose part twice scheduled only one expiry. The first callback removed the repeated hint. [Editor feedback](../frontend/src/flow/Feedback.tsx) now gives each notice its own 4.7 seconds and keeps errors until dismissal or an explicit transition. Nine paths share a reset. Cancelling a drawing clears just its error. Studio and Workspace use the same accessible banner. Workspace releases busy state in one place and leaves rejected dialog writes to their local editors. The five production files gained 130 lines and lost 169.

The [Chrome regression](../frontend/tests/feedback.browser.mjs) delivers callbacks out of date, cancels two jobs and injects a failed scan. Only the second timer removed the repeated notice. The scan error survived the previous notice's expiry. English and Chinese login checks saw one request per deliberate submission before and after the change. Dismiss now has an explicit button type. Independent checks covered rejected drafts, duplicate boxes, Escape and Cancel. Separate 503 probes kept track limits and finish removal open with the original payload. Enter retried each write once and succeeded.

Chrome loaded the two local MP4 previews with saved selections in isolated catalogues. A used English and cars 4 and 5. B used Chinese and cars 14 and 17. B exceeded the initial 8.5-second readiness wait and passed separately with an 18-second allowance. The cause of the initial delay is unconfirmed. Both repeated hints survived the first deadline and expired on their own. A simulated Find cars failure stayed until keyboard dismissal. Escape from manual drawing preserved both names with no save requests. These checks exercised the client with stored boxes and no new detector or ReID inference.

`python dev.py changed` passed 205 frontend tests, TypeScript, the production build and all three Chrome exercises. To roll back, revert the feedback commit and rebuild the frontend. No data conversion is needed.

## Fastest lap and comparison selection

From `10dc5b6`, [records](../frontend/src/replay/records.ts) selects the original lap object and keeps the first equal time in input order. The timing panel still filters invalid laps. All equal fastest times can be highlighted while the CSV marks a single personal best. Comparison selection now checks the fastest lap from each other car without building and sorting a list of all laps. It falls back to a different lap of the displayed car when no rival has laps. Across six production files the change removes 38 lines net.

* [Records tests](../frontend/tests/records.test.mjs) and comparison tests cover empty results, ties, an estimated winner, lap zero and a slower rival. An independent seeded comparison found identical choices in 11,261 cases and identical CSV text for 701 tables. A separate check of the panel, chart and playback clock covered 27,000, 18,000 and 18,000 cases respectively.
* The Chrome exercise selects lap two, returns to the fastest lap, then switches to full playback at the shared crossing. Frame 173 shows 8.001 s at the finish and 0.024 s into the next lap. The comparison opens with Amber lap 1 against Amber lap 2. Additional temporary responses checked tied estimates, zero duration and a zero-length frame interval.
* The previous two-recording fixtures had no complete laps. Both returned no comparison. A second run used temporary copies of the same stored observations and a test gate from (1100, 500) to (1260, 500) in both images. On A, car 4 lap 1 and car 5 lap 2 were the fastest for their cars and selected each other. On B, car 14 had no lap and car 17 lap 2 was its fastest. B lacked a reliable reference trace for a comparison plot in either build. The six lap intervals, selected rows, chart labels and downloaded lap CSV files matched the baseline. Each offline file matched its editor's CSV byte for byte. This verifies review behavior with stored observations, not detection accuracy or official timing.
* On Node 24.22.3 generate six cars with zero-based indices i and j for car and lap. Use lap times `10 + ((71*i + 613*j) % 983)/100` and show car 1 lap 1 with both identifiers one-based. Alternate builds, discard one warmup and take the median of five batches of 10 calls each for 1,000 laps per car, or 8 calls each for 10,000. Time per comparison went from 1.890 to 0.019 ms and 21.630 to 0.163 ms respectively. This operation runs on comparison changes. Decoding and rendering are excluded.

Reverting the client change restores the previous readers. The stored reports, API and CSV format are unchanged.

## Telemetry and frame navigation

Starting at `d1ca9b0`, the editor and offline player each built their own car picker and lap, distance, speed and coverage readouts. Shared telemetry keeps the offline distance-first order and the editor's speed-first order. The editor shows frame detail, uncalibrated records or calibrated readings. Changing the car or the speed unit refreshes the totals independently of the playhead. Counting the shared component, the affected production code shrank from 873 to 842 lines. A TypeScript syntax tree walk counting conditional expressions and their conditional ancestors found 45 ternaries before and 38 after. Maximum ternary nesting fell from five levels to two.

[Frame navigation](../frontend/src/replay/frameData.ts) uses the ordered search in [paths](../frontend/src/replay/paths.ts). It finds the first gap whose last frame is at or after the playhead, and the first identity match strictly ahead. Only identity navigation wraps. The panel finds the first gap lasting at least half a second once for a given gap list and frame rate. [Boundary tests](../frontend/tests/paths.test.mjs) include leading, trailing and absent gaps. A late seek through 8,192 gaps and 8,192 matches dropped from 16,386 indexed reads to 29. [Chrome](../frontend/tests/sparseReplay.browser.mjs) exercises gap navigation with Enter and wraps a simulated identity match to frame zero.

* The same temporary Runs and calibration as the [analysis readiness exercise](#analysis-readiness) used a completed outline check. Chrome loaded A and B in both the editor and locally exported HTML. All 24 snapshots of selected car, playhead and panel text matched the baseline, including keyboard jumps from frame 39 on A and frame 622 on B. The four cars covered 5,398 frame positions with identical navigation. These fixtures contained sparse observations and no completed laps. Identity events for the comparison were simulated after holes.
* Portable reviews made no network requests. Eight unit changes across the two files at 1,366 and 940 pixels matched the previous build and source speed, distance and lap values. The car selector now shows the selected name as a tooltip offline as well. A separate two-lap editor fixture retained two completed laps and the same three readings after switching English to Chinese, visiting Frame data and returning to English.
* Repeating the [lookup measurement](#analysis-readiness) with alternating builds on Node 24.22.3 took less than 0.001 ms per visit on A and B in both builds. On the synthetic 180,000-frame case, the median fell from 1.253 ms to 0.00058 ms, with one 0.57 ms scan for the first long gap. These numbers exclude decoding, rendering and inference.

Revert the client change to restore the previous panel and standalone exporter. Existing exports and stored Runs need no changes.

## Analysis readiness

At `390399e`, Frame data enabled Track again and Scan gaps while the first outline response was held. With an unsaved grid draft, switching to Cars also enabled Find cars and Follow before the first outline was accepted. The same scenario on the candidate offers a direct return to the calibration draft, preserves its corners and allows manual selection.

The [limits exercise](../frontend/tests/limits.browser.mjs) holds the first check while the driver clears the corners, visits Cars and returns to the draft. Two Reset transitions reuse the original request. The [correction exercise](../frontend/tests/correction.browser.mjs) supplies a gap at frame 20. Reselect car remains enabled while both analysis actions wait. A saved outline followed by refreshed measurements and a failed optional check each restore the actions without launching a job. A separate Chinese Chrome pass covered the draft message, direct grid return, manual selection and Frame data controls before and after an optional failure. [Engine checks](../frontend/tests/engine.test.mjs) distinguish device discovery from detection preferences and bidirectional recovery.

Chrome also opened temporary Runs with the original media and stored observations at frame 39 of A and frame 622 of B. Test calibration and a held outline response simulated an optional check that returned 503. Each editor made one outline request and no analysis request. Track again became available and Reselect car stayed available. Scan gaps stayed disabled because these sparse tracks omit frames entirely. The correction exercise above covers a recorded row marked unobserved, which can be scanned.

Follow-up measurement on the same local Node runtime used the panel's current lookup expressions. At 30 fps, generate 180,000 frames with every third row unobserved, every twentieth row reidentified, no long gaps and the detail panel closed. Visit 200 frames counting backwards from the end in steps of 17, wrapping within the final tenth. After one warmup, the median of five batches was 1.69 ms per lookup for 60,000 gaps and 9,000 matches. The same lookup on stored observations for A car 5 and B car 17 took less than 0.001 ms per visit with 8 and 16 gaps respectively. This measures lookup cost only, excluding rendering and decoding.

To roll back, restore the client at `390399e`. The API, stored files and tracked results are unchanged.

## Scan and selection ownership

At `d091430`, Find cars returned candidates for missing, stale and foreign setup versions. A peer edit while the worker waited or while detection ran also returned HTTP 200. The [API checks](../tests/test_report_reopen.py) use controlled detections, real frame reads and projection. Stale requests and queued work now stop before the first frame read. An edit during detection discards the result, leaves saved tracks unchanged and releases capture admission. Suggestion confirmation covers missing, stale and wrong-owner headers plus a matching 204 response without reading metadata or tracking data.

Temporary copies of A at frame 39 and B at frame 622 used the real image, two decoded background frames and the camera projection. Stored boxes for cars 4 and 5 on A and 14 and 17 on B stood in for detector inference. Both old setups and both changes during detection returned two candidates on the baseline. All four returned 409 with no candidates on the candidate build. Fresh requests returned two suggestions inside a test outline and zero after moving it away. Twelve confirmation checks across both recordings covered the owner and version with video access forbidden. This comparison measures selection isolation. It does not evaluate RF-DETR or ReID.

The [Chrome checks](../frontend/tests/selectionScan.browser.mjs) delay a pick, rename a draft and verify that the old response cannot undo the edit. They switch from a pending scan to manual selection, use Escape, select two cars from one scan and reject a stale overlay click after a real peer save. A first implementation allowed an automatic scan to conflict with the editor's own first limits check. With the check delayed, the final client keeps manual selection enabled and submits once using the accepted version. A failed optional check releases the scan. A setup conflict focuses Back to runs without a second request.

On the synthetic oval, 20 alternating in-process TestClient requests after three warmups per route gave a median of 7.87 ms for confirmation and 12.66 ms for full metadata. This is a local comparison of two request paths. It excludes browser and network latency. The additional request is made only on a suggestion pick.

Revert client and service together to `d091430` to roll back. No data conversion is required. The old client does not send the required setup on linked scans.

## Recorded job boundaries

At `ccf4fca`, submitting an old setup to `/recover` queued work. Drawing an outline while a job waited did not prevent recovery. Clearing it, changing the scale or changing the lens during recovery still rotated the saved tracks. A temporary lens in the projection step moved a test point past the 13 m edge even when the original lens returned before publication.

The [Run tests](../tests/test_report_reopen.py) hold a real API request at worker entry, replay it deterministically and control gap review. They check the stale and missing setup cases, saved bytes, absence of a new undo copy, the temporary lens and a positive control with a moved finish measuring 8.375 seconds. A separate threaded CPU check on the oval covered frames 374–389 with and without retaining the prefix. Removing the outline stopped both publications. Clearing the finish allowed both through and preserved the prior tracks for undo. The [Chrome exercise](../frontend/tests/setupRead.browser.mjs) submits a stale selection to the real route and separately simulates a delayed worker conflict. Both focus Back to runs without a second submission or an unrequested report read. On a first analysis with no saved track, the initial candidate issued a hidden frame scan when the conflict cleared the job. The final check enables detection and verifies the driver can press Enter to return without any scan.

Six additional recovery probes changed the camera inputs during gap review. A changed active grid stopped publication. A disabled grid, a grid stamped for another video, an empty outline, a lens without an outline and a new finish reference all allowed publication. The additional Studio API and Run ownership groups passed 67 checks with some overlap with the incremental selection.

Two temporary libraries used real MP4 frames A 39–62 and B 622–645, two initial boxes per recording from stored observations and permissive test outlines. The CPU tracker ran with RF-DETR, bidirectional review and appearance learning disabled. A barrier after gap review allowed a peer edit before publication. On the baseline, all four stale submissions or publications replaced both tracks and undo. With the change, two stale requests returned 409 before work. Two late changes produced terminal setup conflicts. Both files stayed byte-identical in all four cases. Clearing just the finish allowed both jobs to publish 24 samples per car with limits enabled, rotating the prior tracks into undo. Editor and saved reports reopened under the original owner each time. Neither queue retained active work. These short checks establish isolation and publication behavior only. They do not measure tracker accuracy or lap quality.

To roll back, revert the client and service together to `ccf4fca` after jobs have stopped. This change adds no storage format. Older clients cannot start linked jobs without sending the setup version.

## Offline geometry after setup edits

At `7c5d643`, prepare a calibrated report online, change the finish or the boundary and disconnect the recording before the next measurement. The [saved report](../tests/test_offline_report.py) returned 409 because its camera key included the entire calibration. In a second race at `f1f75c9`, a [queued reader](../tests/test_report_reopen.py) resumed after the new setup had already produced valid measurements. The response was rejected but the old projection replaced the current archive. The regression test now checks the saved bytes and the latest scale after disconnecting.

The two-lap oval control initially measured about 8.00 and 8.75 seconds. Moving the gate to the opposite side produced one 8.375-second lap both online and after a restart without the camera or alignment cache. Clearing the line in [Chrome](../frontend/tests/savedReport.browser.mjs) showed zero laps, no old times, a missing-line explanation and a working keyboard return. A moving-camera control kept the missing position at frame 64 and missing speed at 65. A line on unprepared frame 380 outside frames 0–360 required the original. [Projection tests](../tests/test_bird.py) cover grid and manual references, invalid frame labels and fixed-camera behavior after dropping an extra transform.

On temporary copies of A and B, two cars per recording used stored observations over 900 and 1,799 frames. Each recording used a test rectangle and gates for consistency testing. Clearing the line, moving it and changing the boundary gave six failures on the baseline and six successful offline reads after the fix. Camera decoding was forbidden during offline reads. Cars, samples, setup, timing summaries and ranges matched the corresponding online controls. The archive stayed unchanged through all three edits. Neither recording produced a complete lap with these test gates. The oval supplies the positive timing control. These checks do not establish physical scale or tracker accuracy.

The archive format changed. Older experimental calibrated reports need one online open to prepare the new projection. To recover the previous format, revert this module to `f1f75c9` and reopen with the original media. No timing journal or tracked sample is converted.

## Consistent report reads

At `7c5d643`, a peer cleared the finish after a Chrome editor received its metadata. The editor then accepted a report with zero endpoints alongside a setup with two. A second reproduction overwrote the finish during the read after a successful edit. The editor silently accepted the peer's measurements. [API checks](../tests/test_report_reopen.py) also reproduced the race during measurement and during serialization of a timing-only result with an unchanged file timestamp.

The [Chrome checks](../frontend/tests/setupRead.browser.mjs) change the finish through the real API. The first open now receives a 409, reads both resources once more and shows the cleared line. After a save, a new conflict instead focuses **Back to runs**. Enter returns to the Run list without another write. A simulated tracking job completed during a real line edit, used the saved setup and rejected a peer's later change. An [empty outline check](../frontend/tests/reportConflict.browser.mjs) verifies that even a first limits check without a mask must refresh against its own setup.

On copies of A and B with existing detections, both initial editor reads and reopens sent the reviewed setup. A new timing line invalidated old reads before and after warming the cache. A matching read showed the correct line and reused the same track version. The two accepted responses were byte-identical on each recording. Before editing, all 36 replay hashes, report bodies and CSV and JSON exports matched controls. Saved review also worked after removing the disposable media. These checks reuse existing tracks and do not evaluate identity accuracy.

Revert the editor and API together to `7c5d643` to restore the previous behavior. This change introduces no new persisted report fields.

## Concurrent setup edits

At `af94b77`, open the same Run in two Chrome windows. Clear the finish in the first dialog without saving. Move it on the same overhead map in the second and save. The first window could then erase the new line with HTTP 200. In a separate API reproduction, a slow first calibration hid a timing line saved while its automatic limits check was running.

The [two-window check](../frontend/tests/setupConflict.browser.mjs) now expects a setup conflict, a visible instruction in the original dialog, the second window's exact line on reopen, a successful fresh edit and a refreshed report. Retrying in the old window also failed before reopening. The test restores the original fixture. A separate manual-outline exercise cleared the finish during drawing, rejected the older outline and left the drawing dialog open. [Run source checks](../tests/test_run_source_ownership.py) also cover same-file links, stale or absent versions, a lens fit racing a manual outline, tile fitting after a lens change, late timing edits, skipped limits and independence from track renames. [Draft tests](../frontend/tests/setup.test.mjs) distinguish a matching first outline from an unrelated replacement. The [report conflict exercise](../frontend/tests/reportConflict.browser.mjs) checks the warning when a draft can no longer be restored.

On temporary copies of recordings A and B with saved detections, both stale timing clears returned 409. A fresh open showed the new line and allowed a clear without changing the track version. Results, CSV, JSON and 36 replay image hashes matched the prior controls before the edit. Both cars' boxes and selected telemetry matched at nine source frames per recording. Removing the original from each disposable catalogue still allowed saved review. This checks editing and playback with existing tracks. It provides no new detection accuracy measurement.

The write guard coordinates one Studio process. A further check opened the measured Run, cleared the finish in a second request, then loaded the first window's report. The initial metadata contained two endpoints and the report contained zero. Both reads succeeded. The stale write returned 409. [Consistent report reads](#consistent-report-reads) address that separate display issue. Revert the client and server together to `af94b77` to recover the previous behavior. There is no catalogue conversion.

## Concurrent report edits

At `5b3cd02`, open the same Run in two windows. Have the second rename a car and restore its original name. The older window could still rename that number, even after a replacement with identical bytes. A queued recovery could also consume a newer file or overwrite it during publication.

The [two-window Chrome exercise](../frontend/tests/reportConflict.browser.mjs) uses real rename requests and keeps the same in-memory draft map. Verify the pending name survives reopening the original version. After the other window writes, expect a conflict with the old input still editable. Check that the outgoing tracking request carries the old version using a simulated rejection. Reopening through Runs must discard the obsolete draft and allow a fresh rename. The same exercise checks replacement before and during calibration refresh. A stale view offers a return to Runs. A transient error retains read-only retry.

[API and worker tests](../tests/test_report_reopen.py) cover identical file replacement, equal-length edits with preserved timestamps, missing preconditions, first analysis, delayed measurement, a queued job and replacement immediately before publication. The [Run test](../tests/test_activity_api.py) performs real tracking twice on one of two links with identical clip bounds. An old correction or rename must fail without affecting the other Run. A current correction must succeed.

On temporary copies of [recordings A and B](#recording-checks), rename the second car, restore its name, then submit both an old rename and an old two-car tracking request to the actual API. Both returned 409 on each recording. The queue stayed empty. Result bodies, JSON and CSV exports and 36 report replay hashes matched the preceding build. The saved reports remained accessible after removing the test media. No inference was run on these two recordings.

For a local timing check, copy each result body to a temporary track file. Interleave 80 reads of each operation using the same two files on Windows. Median version reads took 0.45 ms for A (276,373 bytes) and 0.48 ms for B (219,849 bytes). Median decode plus version check took 8.07 ms and 6.66 ms respectively. These warm file timings exclude video processing, HTTP and rendering. They do not predict performance on a long Run.

This check coordinates windows served by one Studio instance. It does not add cross-process file locking or version calibration edits. Roll back the editor and server together and rebuild. There is no database or recording conversion.

## Sparse replay

On the editor and playback code shared by `3bc0f06` and `15f221b`, omitting rows F20–24 made the editor show the position for F25 at F20 and the one for F30 at F25. Restoring the five rows as explicitly lost samples made the original flow work. The [Chrome regression](../frontend/tests/sparseReplay.browser.mjs) removes those rows for one response. At F20 check an empty overlay, blank coordinates, a highlighted No data row and the camera label. At F25 check the actual position and highlight. Seek back, then jump to F19 and return to F20 with the gap controls.

[Frame tests](../frontend/tests/paths.test.mjs) combine absent and predicted frames in one interval without enabling recovery for nonexistent rows. They also cover empty data, duplicate frame numbers, clipped ends and a long gap. Camera tests check that zoom smoothing stops at a gap and tags return on the first observed frame. An independent comparison of 29,100 dense crops matched the baseline. Another 29,100 sparse crops matched a reference built from contiguous neighbors.

For [recordings A and B](#recording-checks), use the original frame numbers from the stored detections. A contains 900 frames for two cars and B contains 1,799 for two cars. Compare lookup, nearby rows, gap membership, tags and crop availability with a separate map keyed by frame. All 5,398 car and frame pairs agreed, including 2,400 observed rows and 2,998 absent rows. In Chrome check both overlays and the selected car's pixel coordinates at nine positions per recording. These include cars 4 and 5 at F103, cars 14 and 17 at F633, and the gaps at F222 and F716. All 36 report replay hashes, results and JSON and CSV exports matched the previous build.

The inputs contain saved detections, not a fresh tracking run. This exercise does not establish vehicle identity after an occlusion. To roll back, revert the client module and rebuild. No stored samples, report coverage or tracking code changed.

## Draft boxes and report focus

At `3bc0f06`, open Frame data for a single car, reselect at F20, pick the original and a second car, then remove the original. Chrome still offered Resume from F20. The API accepted a different car ID and the worker replaced it with the old ID. Editing a saved name could also overwrite an unsaved box name, and restoring boxes during manual selection left drawing active.

The [selection tests](../frontend/tests/carSelection.test.mjs) cover slot reuse, pending names, range boundaries and clearing a redraw. The [correction exercise](../frontend/tests/correction.browser.mjs) removes each car in turn. Only deleting the extra car keeps Resume available. Dismiss the replacement prompt and check that nothing was written. The [editor exercise](../frontend/tests/carEdits.browser.mjs) switches between telemetry and pending boxes, tests a rejected rename and restores the boxes during drawing. A simulated completed job must start with the new report's first car in both places. Its request contains no local links.

The [API test](../tests/test_studio_api.py) rejects a different car before queueing. The [worker test](../tests/test_tracker_adapters.py) rejects that change before mutation. An accepted correction retains the original starting box and the submitted name.

Replay [recordings A and B](#recording-checks) with the saved detections. All 36 replay hashes, results and JSON and CSV exports matched `3bc0f06`. Both recordings kept a draft name and the other car's telemetry through redraw and Escape. The F50 draft survived the canceled move to F20. Picking both saved candidates at F103 and F633 used one simulated scan per recording. With media removed from each temporary copy, all four sample counts remained available. These checks cover editor behavior and saved results. They do not measure ReID accuracy.

This step alone could not detect a second window replacing a report with the same car number. The [publication check](#concurrent-report-edits) covers that case. To roll back, revert the selection, playback, request and server changes together and rebuild the frontend. No storage conversion is required.

## Selection frame and scan results

At `b394727`, scan at F0, move to F20, draw a car and accept the new start. Scrubbing back to F0 showed suggestions from the old scan. During a redraw, the camera hid the suggested boxes but the picker still allowed another car to be added from a card.

The [selection rules](../frontend/src/analysis/selection.ts) use the playhead on an untrimmed recording with no selected cars. A range or a selected car anchors the next scan at the start. Moving the start keeps an existing scan only when it already belongs to the new frame. The picker and camera share the same filtered candidates. Redraw hides them temporarily. Clicking the name field leaves the tool active.

The [Chrome regression](../frontend/tests/selectionScan.browser.mjs) supplies two deterministic candidates. It checks F0 → F20 → F0, starting a new scan from the correct frame, redrawing, clicking the name field, Escape and choosing two cars from a single F30 response. A separate delayed-response check handed control to manual drawing before the scan finished. No late cards appeared. With a delayed device check and a fresh recording, automatic detection ran once. Starting manual selection before the check completed kept detection off until explicitly requested. In both cases returning from the report reused the scan.

For [recordings A and B](#recording-checks), feed the two saved boxes at F103 and F633 respectively through the detector response in Chrome. Pick one car, enter redraw, cancel and pick the other. Each recording required one simulated scan and no persistent writes. All 36 replay hashes and both JSON and CSV exports matched the earlier navigation baseline. This verifies the client workflow only. Detector accuracy was not measured.

To roll back, revert the selection helpers, range and detection hooks, picker, workspace and tests together and rebuild the frontend. The server and stored results are unchanged.

## Editor navigation and return

At `0651835`, opening Tracking with Enter left focus on the page body. Opening Place the line at frame 51 and pressing Escape removed the report. The guided grid offered to return to analysis even when entered from Cars. The manual save path could instead send the driver from a report to the Cars step hidden behind it.

The [finish checks](../frontend/tests/limits.browser.mjs) use a measured oval. Clear the line, fail the first refresh and retry without a second write. At frame 51, press Enter, Escape and Enter again. Confirm keyboard focus, the preserved report position and the frame in Camera view. Enter the grid from both Cars and the report and follow the corresponding button. Delay the overhead request on a report without a cached map. The report must ignore input while waiting. Saving the replacement line sends one write and loads the updated report even when the track limits stay unchanged.

The [two-Run exercise](../frontend/tests/editorNavigation.browser.mjs) links one file to Warmup and Test tires. Edit the ranges to F0–F40 and F120–F200, decline a move to F20 in Warmup, switch Runs and return with the keyboard. Check both ranges, the playhead and the car selection separately. Independent checks covered 119,499 navigation transitions, 132,300 range decisions and 72 draft and reference-frame cases.

On [recordings A and B](#recording-checks), compare six positions per recording across the camera and both car views using saved observations. All 36 hashes, both result bodies and JSON and CSV exports matched the baseline. Set the end to F50, decline a move to F20 and reopen. Both selections and the edited end survived for each recording, without writes. Reopening both saved reports with the media copies removed made no media requests.

Revert navigation, draft handling, range edits, report refresh and their consumers and tests together and rebuild the frontend. Drafts last only for the open Studio window. This change does not convert persisted data.

## Editor source ownership

At `54d10e1`, two links covered the same frames of the same asset. In a temporary database, move one link to another Run while an old editor is open. The original selection could still rename a car or write calibration. Moving it during boundary detection also published the old request. This uses an injected catalogue change. The normal UI does not offer reparenting.

The [regressions](../tests/test_run_source_ownership.py) check missing and incorrect header combinations, stale writes, queue admission, a valid new owner and a move during metadata or calibration work. Eleven separate fault injections moved the link during camera metadata, grid inspection, seam or grid detection, lens estimation, timing, tracking admission, calibration, automatic limits, finish conversion or a rename. Each returned 404 with unchanged work files.

On the 390-frame oval, count calls to `RecordingStore._scan` and `ActivityCatalogue.recording` for one request per operation. Use the same calibration on both builds and request a backfill after the first save already checked the limits. The candidate sends all three IDs. This measures work counts only.

| Operation | Media scans, before → after | Binding lookups, before → after |
| --- | ---: | ---: |
| Save calibration | 4 → 1 | 4 → 2 |
| Overhead preview | 3 → 1 | 3 → 3 |
| Already checked limits | 3 → 1 | 3 → 1 |
| Calibrated report | 1 → 1 | 4 → 4 |

On [recordings A and B](#recording-checks), the six seeks per recording matched all 36 baseline camera and focus hashes. Results, JSON and CSV exports matched byte for byte. The same Session contained a separate 3.750-second timed lap and another untracked view. Both returns restored the selected source and search text without writes.

In another temporary library, use two linked Runs of the oval with real CPU tracking. Cancel the first, complete the second, then repeat with the first report response carrying the wrong Run. Switch to Chinese and refresh. The retry recovered the completed report without another submission, status poll or write. Only the second Run had results. The [browser exercise](../frontend/tests/startup.browser.mjs) repeats the response mismatch for both a new and a previously tracked recording.

In Chrome, inject a response with the other Run ID when switching clips of the same camera file. The current report and selector stay on Warmup. Retry opens Test tires. Returning to the list restores keyboard focus to that Run. The desktop and hosted OpenAPI schemas both list the three selection headers on 17 editor operations.

`python dev.py changed` passed 410 Python tests, 158 frontend tests, the production build and all three Chrome exercises. After adding coverage for scans, drafts and bookmarks, the ownership suite passed 17 tests and the full frontend suite passed 160 tests.

For rollback, revert the editor and server change together and rebuild Studio. The catalogue, tracks and exports need no conversion. An updated client rejects unconfirmed responses from an earlier server.

## Saved recording reports

At `348eec8` a missing video disabled its report. The new owner-scoped read returned 404 on that baseline. The [API checks](../tests/test_offline_report.py) prepare a 390-frame oval, remove the original and the disposable alignment cache, restart Studio and compare both laps, statistics, world positions, speed and race analysis. They reject decoder, renderer and media-discovery calls and compare file contents and timestamps around each offline request. The timing-line control needs no prior report and has no measured speed.

The [Chrome exercise](../frontend/tests/savedReport.browser.mjs) changes media discovery for the same oval. It checks keyboard return, lap paths, speed comparison, a wrong Run response, retry and a Chinese 360 px layout. A separate run with the original actually removed also exercised the reconnect prompt and refreshed source action. The editor and media routes still reject missing or replaced recordings.

On [recordings A and B](#recording-checks), reuse the same saved detections and a second, untracked link to each file. The online results, JSON and CSV exports matched the baseline byte for byte. At six positions per recording, all 36 camera and car focus hashes matched. After moving each temporary copy away, both reports matched every baseline result field, including 664 and 676 samples on A and 289 and 771 on B. Chrome requested no media or Run timing details, sent no writes and returned focus to the chosen source. These recordings exercised uncalibrated review. The oval covered calibrated measurements. No tracker was retrained.

The integration run passed 655 Python tests, including Windows upgrade. The final focused run passed 86 overlapping tests, including additional malformed inputs, repair after a truncated projection, a simulated camera pan and a registration gap. The final frontend run passed 158 tests and the production build. All three Chrome exercises passed. The reconnect case was also run separately with the source removed from a temporary library and its return simulated in discovery.

To roll back, revert the report change and rebuild the client. The earlier version ignores the extra projection file and uses the same catalogue and tracks. It requires the original media to open the editor.

## Relational Run ownership

On `5186a9e`, leave a valid view and report in a disposable library and remove only the owning Run from the Session document. Results, JSON export and car rename all returned 200. Changing the asset or either explicit frame bound in that document had the same effect. A recovery worker also published after the Run ID was changed directly during gap review. These cases required injected catalogue inconsistencies. Normal Trash already refused to remove a busy source.

The [catalogue tests](../tests/test_run_source_ownership.py) now exercise actual parent keys, a damaged library opened with foreign keys disabled, a duplicate link, shared assets, mismatched bounds and out-of-range samples. A trigger rejects child writes during a Session rename. A separate check moves a timed Run to a different Session and verifies neither Session can claim its timing. Rebinding the source during measurement discards the result. [Worker checks](../tests/test_web_services.py) also change ownership before publication and verify both the original report and backup state. Renaming and reordering while waiting for the worker still allowed publication.

An independent SQLite check verified four primary-key searches for one recording. The Session detail plan used the Session key, `session_runs` and `ordered_sources`. Foreign-key and integrity checks passed before removal, while a Run and then its Session were in Trash, and after both restorations. An older `activities.sqlite3` retained its original bytes and timestamp. The fresh library first showed zero Sessions.

For the service comparison, create one Session with the indicated number of Runs. Only the final Run has timing, with a single 3.750-second lap. Verify that both builds return that lap and mark only that Run as timed. Alternate build order for 16 paired rounds and discard four warm-ups. The Windows medians below include SQLite access and the indicated service call. They exclude HTTP, rendering and real camera latency.

| Total Runs | Run summary, old → new | Session laps, old → new | Full Session with Run list, old → new |
| ---: | ---: | ---: | ---: |
| 4 | 1.45 → 1.56 ms | 1.58 → 1.67 ms | 3.37 → 2.88 ms |
| 500 | 2.13 → 1.57 ms | 4.12 → 1.80 ms | 10.40 → 8.24 ms |
| 2,500 | 4.58 → 1.91 ms | 13.57 → 1.73 ms | 39.26 → 27.66 ms |

Timing reads were slightly slower for four Runs. The first relational implementation also regressed long lists. Building the public list directly from typed Runs removed a second transformation of every child. These profiles used no linked video files. They do not estimate throughput for a library full of cameras.

In Chrome, two same-name Sessions included two Runs sharing a video, an additional camera, and timing without video. Job recovery, a failed recording switch, retry, selection and return focus all retained the intended link. The two [real recording replays](#recording-checks) used stored detections and fixed link IDs. All 36 camera and follow-view hashes, result bodies, JSON and CSV files matched. The separate generated 390-frame recording used the CPU worker. The first Run was cancelled and the second alone received a complete report. No tracking model changed.

The OpenAPI comparison covered 76 Studio paths and 80 with archive routes enabled. Only the optional `start_frame` parameter of `find` changed. Omission now selects the linked start. An explicit out-of-bounds request failed before decoding. Windows logged preview connection resets during browser teardown. Independent external writes between the last ownership check and filesystem publication cannot be made atomic by SQLite. For rollback keep both libraries and use `5186a9e` with the original one. See [storage and recovery](ActivityWorkspace.md#storage-and-recovery).

During integration, `python dev.py changed` passed 643 of 644 Python tests, 157 frontend tests and the production build. Windows Application Control blocked the temporary upgrade executable with WinError 4551. The installer and its test were unchanged. All three Chrome exercises passed separately. After the final list projection change, 79 focused Python tests passed, followed by all 11 ownership tests including two additional cases. These suites overlap. The two replays, mixed Session check and generated CPU run passed again on that build. No installation or hardware camera check was performed.

## Tracking job identity

On `3436878`, return a valid active job for a known link in a loopback Chrome exercise. Change only the job ID on the first status response. The client polled the other ID and displayed its error. Keeping the job ID and reporting completion for another link triggered an extra report read. A separate submission test returned a job for the other Run on the same file. The client offered Cancel and attempted to cancel that job. The browser intercepted every simulated job command.

[Submission and polling](../frontend/src/analysis/trackingJob.ts) now share the source check. Startup skips unusable job IDs. Each status must also match the requested job ID before the client handles progress, completion, cancellation or failure. The [startup exercise](../frontend/tests/startup.browser.mjs) advances time past the next poll. Each mismatch made just one request for the original job, kept the initial report and sent no write. A valid completion read the updated report and opened the correct Run, including after an earlier test removed the finish line.

In English desktop and narrow Chinese Chrome, a mismatched submission displayed a warning and retained the selection. There was no progress bar, cancel control or follow-up request. The valid retry showed 33 percent progress and cancelled only the returned job. These checks used simulated job responses. A separate Chrome run on an isolated 390-frame generated recording used real CPU tracking. It cancelled the first Run and finished the second on the same file. All 48 polls matched the submitted job and link. Only the second Run gained a report, covering frames 0–389. Returning to the list focused the second link.

An isolated Chrome check used two Sessions named Practice. In one Session, two Runs shared a file, the second had an additional camera and the third had only a 3.750-second timing lap. Each camera link had a distinct car name. Recovery skipped a blank job ID and a raw asset ID, then opened the second camera of Run 2. A simulated 503 on Run 1 left the original camera selected. Retry and a switch to the shared file in Run 2 each showed the expected car. Keyboard return restored focus to that link and later to the timing entry. Timing review made no recording requests. No writes occurred. The dashboard exercise checked the totals separately.

Both [real recording replays](#recording-checks) matched the baseline at 36 main and follow-view positions. Results, JSON and CSV bytes matched using saved detections. Windows logged connection resets during preview teardown. The identity checks leave backend work alone after a mismatched response. Reloading can recover an active task from the queue. Revert the client checks, translation and associated tests together. No stored data changed.

## Report identity

On `9e1608f`, place the second Run's `tracks.json` in the first link's folder in an isolated library. Use one recording and two partially overlapping intervals. The first link returned the second report and exported its rows. Renaming a car edited the misplaced file. Resume entered the queue before failing. In a separate Chrome exercise with two full-length links, Studio displayed one Run's title and the other Run's car with no warning.

The [API regression](../tests/test_activity_api.py) uses frames 0–11 and 4–15. Both contain frame 5. A different or missing link ID now returns 409 for results, both exports, rename and resume. Restoring the original allows resume from frame 5 with the prefix intact. The [worker check](../tests/test_web_services.py) verifies that a queued recovery encountering a raw asset ID stops before gap review or publication. The original bytes remain intact. A new analysis that discards the old result still follows the regular publication workflow.

The typed report model and its tests were later removed with the projection. [Archive checks](../tests/test_analysis_contract.py) open two snapshots of the same recording and an old result without a video ID after the file is removed. Renaming the Python model adds no fields to JSON or ZIP payloads. Complete OpenAPI documents matched the baseline for Studio (76 paths) and legacy mode (80 paths). A link ID check cannot establish that the contents of an externally edited report are trustworthy when its ID was also rewritten.

In English desktop and narrow Chinese Chrome, the client refused a mismatched report both on direct open and when switching from a valid report. The original report remained selected after a failed switch. Restoring the correct file allowed retry and keyboard return to the second Run. The client also rejected an injected 200 response carrying another ID. These exercises used a generated AVI, two links and distinct car names. The [job recovery exercise](../frontend/tests/runDesk.mjs) covers a server returning the asset key in place of a link.

With fixed fixture IDs on [recordings A and B](#recording-checks), each results response, JSON download and CSV download matched the baseline byte for byte. All 36 camera and follow-view hashes matched. Both returns restored the selected source and search without writes. Windows logged connection resets during preview teardown. These checks used stored detections. No model was retrained.

Revert the model, recording reader, API callers and client reader together. Existing reports, archive members and catalogue rows need no migration. To resolve a mismatch, restore the original file for that link. Changing a stored ID by hand can associate measurements with the wrong Run.

## Linked report open

On `983fdf5`, opening a calibrated report listed the entire media directory four times for metadata and three times for results. With no calibration the timing line added one more listing. Studio now looks up the selected link first. The [metadata route](../src/web/routes/recordings.py) and [result service](../src/web/services/result_service.py) each use one verified recording for that request. After probing metadata or waiting for projection, the server rechecks the binding and file without enumerating the directory again.

Use the [browser fixture](../tests/browser_fixture.py) to seed a calibrated 390-frame oval and a measured Run. Use the same saved projection and timestamps for both builds. Through desktop TestClient, read the link metadata and results in [client order](../frontend/src/library/openRecording.ts). Alternate the order of the two builds each round. Discard two warm-ups and take the median of 12 combined times per build. Count directory entries separately. For the larger libraries add 1,000 empty AVI files and confirm the target's actual enumeration position.

| Windows library | Baseline | Updated | Directory entries visited per pair |
| --- | ---: | ---: | ---: |
| One recording | 51.40 ms | 48.08 ms | 7 → 2 |
| 1,001 files, target first | 260.35 ms | 61.65 ms | 7,007 → 2 |
| 1,001 files, target last | 253.80 ms | 79.67 ms | 7,007 → 2,002 |

Both responses matched byte for byte in each library. The two lap times, source, catalogue, calibration and stored tracks were unchanged. Only two matching entries needed an asset ID per pair. A late or missing match can still require reading all names. Other tests ran concurrently. These are local API times and exclude browser paint and playback. The single-file results request alone went from 40.33 to 41.89 ms. Measurement, JSON encoding and rendering still run on each report request.

The [API regression](../tests/test_activity_api.py) tracks two intervals in one recording, checks independent bounds and results, and replaces the original between requests. The [projection check](../tests/test_review_boundaries.py) removes the Run while waiting. Both stale reads returned 404. On Windows a case-only rename during either request initially escaped the file stamp check. The [filename check](../tests/test_web_services.py) verifies the actual spelling after the probe. Both requests now reject that change. File size and modification time cannot detect every same-stamp replacement or a change after the last check.

English desktop and narrow Chinese Chrome checks used two Runs sharing an AVI. Temporarily moving the source or the second report after metadata caused a real 404. Restoring the file and reloading returned focus to the selected link. An injected 503 during a switch kept the original report until retry. On [recordings A and B](#recording-checks), all 36 main and follow-view hashes matched at six positions per recording using saved detections. Both visits restored search and focus without API writes. Windows logged connection resets during preview teardown.

A separate ownership check attached both files to one timed Run and reused the first file in another Run with its own report. Taking the second file offline left the first link and the sibling report readable. Moving the timed Run to Trash invalidated its links. Restoring it preserved the 3.750 s journal entry, including while the second file was offline. Returning that file to its original path restored both links. The clips were independent inputs for testing ownership and availability. This check did not assess camera synchronization.

Revert the recording store, metadata route, result service and track snapshot caller together. No data migration is required.

## Automatic calibration cancellation

On `e474c99`, POST an out-of-range reference frame to the automatic grid route. The worker can finish while middleware delivers the first request message. Cancellation then returns that message to the disconnect watcher. The watcher requested a second message, which TestClient could only deliver after the response. The route was waiting for the watcher before sending that response.

The [watcher](../src/web/routes/calibration.py) now checks the existing stop event before each receive. An actual disconnect still signals the worker. The [regression](../tests/test_studio_api.py) simulates a receive completing during cancellation and counts reads. It failed with two reads on the baseline and passed with one on the candidate. The request returned 422 and the next metadata read showed no saved draft.

An independent trace through the real Starlette middleware sent 1,000 invalid references per version. All three observed overlaps on the baseline required the test watchdog to release the blocked task after 400 ms. All six observed overlaps on the candidate completed normally. Another 1,500 candidate requests and a separate 1,000-request check also returned 422 without intervention. These counts describe the local test runs. The application adds no timeout.

An ASGI disconnect after the first decoded frame released OpenCV before 204. Metadata and frame reads still succeeded. On the two [original recordings](#recording-checks), a loopback server received 20 invalid requests per linked source, alternating negative and one-past-end frame indices. Every request returned 422. Metadata, first-frame bytes, catalogue and stored file contents matched before and after.

Desktop English and narrow Chinese Chrome checks used a generated AVI, real decoding and a controlled detector. Returning to Runs or choosing manual corners cancelled the request. A valid result delivered 320 ms later left manual edits intact and issued no save. Explicit retry and save persisted 19 points in a single write. Grid detection accuracy was outside this check.

To roll back, revert the loop guard and regression together. The previous intermittent wait can recur. No persisted state or API contract changes.

## Return after a late vehicle summary

On `8b4ad0a`, return from the second timed Run with the first Run linked to two clips. Hold the next vehicle summary until the timing button has focus and the initial layout has settled. The response adds three sections above the Runs, shifting the list down 187.5 px. The button kept keyboard focus below the window. The [Chrome exercise](../frontend/tests/summaryReturn.browser.mjs) now covers the late response with and without a second delay on Events. It also moves focus with Shift+Tab and scrolls away with the wheel.

| Chrome viewport | Before summary | Original after summary | Updated after summary |
| --- | ---: | ---: | ---: |
| Desktop 1366 × 768 | 650–686 px | 838–873 px | 661–696 px |
| Narrow 360 × 800 | 709–742 px | 896–930 px | 708–742 px |

The values are the top and bottom of the second timing button. The first Run was already visible and kept its scroll position. Comparing scroll offsets alone failed because removing the read-only notice could adjust the page without user input. The final implementation follows the returned control until the first interaction. A wheel gesture ends assistance even at the page boundary. A script that moves the page without an input event can still trigger recentering.

Separate checks exercised English and Chinese layouts, a delayed 503 with short and long messages, retry, blur, 30 and 200 px wheel movements, native scroll anchoring, keyboard paging and reopening with Enter. Clicking the native scrollbar released the observer. Seven visits to Run 9 of 17 showed one observed return control and none after opening timing again.

Both [original recordings](#recording-checks) were replayed at 1366 × 768 using saved results and a separate 3.750 s journal. The summary was held on return from timing and from the recording. Both original timing buttons ended below the viewport. Both updated buttons stayed visible. Exact report links, the search filter and all 36 canvas hashes matched with no API writes.

To roll back, restore `runReturn.ts`, the return effect in `ActivityWorkspace.tsx` and the dashboard exercise together. Storage and endpoints are unchanged.

## Session reads and media discovery

At `6fea6d3`, opening a Session containing only saved timing read all recording views and inspected every file in the owner's videos directory. Removing the recording table broke both list and detail. The [journal check](../tests/test_live_review.py) now reads the Session, its Run and a three-second lap with no recording table or media directory. Independent SQL and filesystem tracing confirmed zero recording reads in both paths, including a timing-only detail with unrelated linked Sessions.

The comparison used two versions in one process with the same disposable SQLite data and FastAPI test clients. Alternate order each round, discard two warm-ups, take the median of 14 pairs and assert the full JSON after every call. The small catalogue had one saved four-second lap. The mixed case added four links covering two independent reports on one asset, a changed timestamp and a missing file. The extra files were short generated AVIs.

| Catalogue | Unrelated files | List before | List after | Detail before | Detail after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Timing only | 0 | 7.32 ms | 5.89 ms | 8.41 ms | 6.38 ms |
| Mixed, linked Session detail | 0 | 9.82 ms | 8.36 ms | 9.86 ms | 7.79 ms |
| Timing only | 1,000 | 186.55 ms | 6.16 ms | 186.03 ms | 6.04 ms |
| Mixed, linked Session detail | 1,000 | 159.00 ms | 10.40 ms | 165.23 ms | 10.43 ms |

The mixed case still enumerated 1,002 names to establish the missing file. It computed two media IDs, checked three file stamps and looked for four independent reports. All unrelated file stat and ID operations disappeared. File digests, journal, link IDs and flags matched. The [API tests](../tests/test_activity_api.py) also remove a report, put a file in place of the directory and delete a binding. The [store test](../tests/test_web_services.py) checks exact case, extensions, directories and traversal names. Filtered reads reject a symlinked media folder. Individual file symlinks were checked using simulated directory entries because Windows denied native symlink creation.

For 500 and 2,000 Runs with no media, only the first lap was measured. The other timing markers were synthetic. A second 24-pair run measured list medians of 21.78 to 20.85 ms and 73.90 to 74.33 ms respectively. At 2,000 Runs the indexed timing lookup added about 0.9 ms. Skipping the view transaction and empty directory saved about 1.4 ms. Detail measurements varied in both directions. Large journals alone showed no consistent speed gain.

The final `dev.py changed` run passed 139 Python checks. An earlier run stalled in the automatic calibration test at the invalid frame request and was stopped after repeated stack inspection. See [automatic calibration cancellation](#automatic-calibration-cancellation) for the follow-up. The Chrome activity exercise passed camera recovery, recording handoff, data-only Runs and interrupted close using a simulated device and real FFmpeg. In a separate browser check, an offline media folder left saved timing available. Restoring it and reloading recovered the original report links.

Both [original recordings](#recording-checks) had a full and a bounded link to the same asset. Only the full link had a report. At 1366 × 980, all 36 canvas hashes matched across six positions and three views per recording, with no API writes. Canvas dimensions vary with viewport size, so compare at the same size. At 1366 × 768 both versions intermittently kept keyboard focus below the viewport after returning from timing. Holding the vehicle summary until after first paint reproduced a 188 px displacement on desktop and at 360 × 800. The summary inserts the vehicle controls above the Run list.

To roll back, restore the workspace, catalogue and store together with their tests. No database migration or media rewrite is needed.

## Recording return and library validation

Compared the production client at `7be3197` with the candidate on the same isolated server. Open a timed Run and a recording in turn. Wait for the journal or the recording preview request before activating **Back to runs**. Measure through focus on the original enabled action. Alternate the two Chrome pages, discard one warm-up per condition and take the median of ten visits per cell.

| Delay added per request | Saved timing before | Saved timing after | Recording before | Recording after |
| --- | ---: | ---: | ---: | ---: |
| None | 3.75 ms | 3.80 ms | 36.50 ms | 34.00 ms |
| Sessions, Events and tracks each delayed 120 ms | 4.00 ms | 3.35 ms | 172.80 ms | 157.20 ms |
| Only Events and tracks delayed 120 ms | 3.25 ms | 3.25 ms | 154.90 ms | 32.55 ms |

All timing returns read the vehicle summary once. Recording returns with unchanged libraries went from five requests to three. They still read Sessions, camera status and the vehicle summary. The clear gain is avoiding two slow library requests. The small local difference can vary. A changed library requires a request after the Session response and the server still scans revision bodies for validation.

The [browser exercise](../frontend/tests/runReturn.browser.mjs) publishes a map and adds an Event through a second client. Only the changed list reloads. The editor shows the new Event and the map picker shows v1. Checks also covered a missing version, a legacy server, account switching, a locked or damaged library and 503 recovery. Moving or clearing focus while waiting prevented a late jump. At 1366 and 360 px the pending notice and retry button stayed visible at Run 35. Desktop search remained clickable.

For [both original recordings](#recording-checks), replayed saved results at six positions each in a 500-Run list. All 36 canvas hashes matched across the main and two following views. The selected Session, filter, exact source link and timing journal survived return with no API writes. These checks cover playback and navigation only.

`dev.py changed` passed 59 Python tests, 156 frontend tests, the production build and three Chrome exercises. After the final notice layout change, rebuilt and repeated the return, library, dashboard and two-recording checks. To roll back, restore the catalogue hook, Studio, return handling and associated tests together. Clients can ignore the optional headers. No migration is required.

## Session navigation and camera takeover

At `6e7c61e`, hold the first camera status read, switch to **Track library** and release a camera belonging to another Session. After **End run** and **Back to runs**, the track form remained open with focus on the document body. The [camera regression](../frontend/tests/cameraSession.browser.mjs) now checks that the Sessions tab and the camera's Session are selected. Enter on the focused timing action opens the same journal without a recording.

The desktop English and 360 px Chinese checks also interrupted saved timing in another Session. The selected Run and search text survived the return. When the camera stopped before its missing owner could be confirmed, a late successful lookup left the previous home tab and selection intact. A simulated web sign-out and sign-in with matching IDs in the next account cleared the query, selection and view.

On the same baseline, opening a report manually and delaying either metadata or results until a different Session's camera took over let a late success replace Live. A late 503 surfaced after closing Live. [Startup checks](../frontend/tests/startup.browser.mjs) cover cancellation during manual and recovered opens. Independent cross-Session checks held each endpoint for both success and failure. All four pending reads were cancelled. Live stayed visible, metadata cancellation prevented the subsequent results request and the camera owner returned without a stale alert. A report already open before discovery finished stayed open.

For [both recordings](#recording-checks), the 500-Run fixture added a second unavailable link to the same file and checked the exact results request. The sample journal read, filter, enabled recording focus and all 36 replay canvas hashes matched. No API writes were issued. Camera input and account switching used isolated fixtures. Physical capture was outside this check.

The [return exercise](../frontend/tests/runReturn.browser.mjs) waits for the chosen recording button to become enabled before pressing Enter. Holding Events for 650 ms reproduced a missed keypress while the catalogue was read-only. All four return targets are checked against the refreshed list, including removal and reordered sources.

We compared one Session with a timed Run and a recorded Run in two Chrome pages on the same isolated server. Alternate which build goes first. Measure from activating **Back to runs** to focus on the original action. Discard one warm-up per condition, then take the median of ten returns. In the delayed condition, hold each request for Sessions, Events and tracks for 120 ms.

| Review and delay | Baseline | Candidate | Reads on each return, both builds |
| --- | ---: | ---: | ---: |
| Saved timing | 3.95 ms | 3.95 ms | 1 |
| Recording | 37.55 ms | 34.75 ms | 5 |
| Saved timing, delayed | 3.45 ms | 3.15 ms | 1 |
| Recording, delayed | 167.45 ms | 165.35 ms | 5 |

All 80 measured returns read the identity summary. The 40 recording returns also checked camera status and reloaded all three libraries. An independent six-sample comparison measured a slower delayed recording return on the candidate (178.75 vs 155.9 ms). The timings vary too much to claim a speedup. Recording return still depends on the supporting libraries.

To roll back, restore Studio and ActivityWorkspace together with the navigation and recording-opening modules. API paths, saved journals, media and on-disk formats are unchanged.

## Long Run list layout

Compare production builds at `d6a11e0` and on this branch in Chrome. Supply one Session with 500 Runs and read the main panel height as soon as the first timing action is enabled in the DOM. The table records the synchronous style and layout work triggered by that read. Each row uses baseline, candidate, candidate, baseline order at 768 px viewport height.

| Width and Session | Baseline | Candidate |
| --- | ---: | ---: |
| 1366 px, mixed | 163 and 141 ms | 78 and 74 ms |
| 360 px, mixed | 175 and 151 ms | 64 and 70 ms |
| 1366 px, one timed Run and 499 empty Runs | 71 and 88 ms | 36 and 37 ms |
| 360 px, one timed Run and 499 empty Runs | 72 and 79 ms | 36 and 29 ms |

The mixed fixture repeats ten cases including zero to three recordings, unavailable sources, timing, long titles and multi-line notes. Initial panel height differed from the baseline by +2.7% at 1366 px and −3.1% at 360 px. The browser replaces estimates with measured heights as the driver scrolls. All Runs still mount. The delay between parsing the catalogue and creating the first timing action varied from 90 to 169 ms on the mixed fixture. These local samples isolate layout cost and do not establish a page-load speedup.

An early version deferred every row. On return from timing the correct control retained focus below the viewport. A single Ctrl+End could stop 3,000 px short. The [Chrome regression](../frontend/tests/longRuns.browser.mjs) opens the journal from Run 213 of 240 by keyboard and checks visible focus, hit testing, source disclosure, disabled controls and End navigation. Independent checks at 360, 480, 681 and 1366 px found one successful read of the intended journal per visit. A separate 500-Run list with 20-line notes exercised browser search, Tab and Shift+Tab across Runs, returning to a second recording and jumping from the top to the last Run. The search field and narrow Session selector kept their own End behavior. At 680, 681 and 900 px the timing action for Run 435 stayed visible on return in both list profiles. Its position varied within the viewport as nearby heights settled.

For [both recordings](#recording-checks), the fixture placed a separate 3.750 s sample lap at position 416 and the recording at 435. The Session filter and focused action survived both returns. Each build read the journal once and the catalogue twice, on entry and on the return from the recording. All 36 canvas hashes matched across six seeks per recording and three views per seek using saved observations. The client issued no API writes.

To restore eager layout, revert the list, stylesheet and return-position changes together. No catalogue migration or media regeneration is needed.

## Saved timing during library loading

At `77d19d8`, delaying either Events or tracks or returning a 503 hid all four timed Runs in a two-Session fixture. The [Chrome exercise](../frontend/tests/savedTiming.browser.mjs) switches Sessions through search and opens a saved journal by keyboard. Each open reads the exact Run once. A delayed success leaves Lap Analysis mounted. A failure leaves **Reload** available after returning. The query, selected Session and timing focus survive retry. A failed catalogue shows no welcome screen. An empty catalogue can show it with creation disabled.

Independent checks covered 360 px and desktop layouts in both languages, late camera takeover, delayed jobs, disabled imports, drag and drop, multiple recording links and the removal of a Session during retry. No media, vehicle library or write requests were needed for read-only review. A server error can appear in its original language alongside the localized notice.

For a local comparison, hold Events for 1.5 seconds after receiving the catalogue. Measure from parsing the list to the first enabled timing button in the DOM, in baseline, candidate, candidate, baseline order. Each Session had one timed Run and the remaining Runs were empty. These observations exclude page startup and video decoding.

| Runs | Baseline | Candidate | Elements in the ready Session panel |
| ---: | ---: | ---: | ---: |
| 4 | 1,558 and 1,541 ms | 6 and 8 ms | 181 |
| 500 | 1,616 and 1,591 ms | 65 and 79 ms | 11,093 |

For [both recordings](#recording-checks), a separate fixture Run stored a 3.750 s lap alongside each imported recording. The candidate could read the lap before releasing Events on A or retrying a failed track library on B. Recording actions stayed disabled until recovery. With saved detections all 36 replay canvas hashes matched the baseline. The filter and original recording focus survived the return. Neither build issued a write. The sample lap tests journal access only.

The large list still mounts every Run. A separate Chrome experiment applied `content-visibility: auto` to each Run and forced layout by reading the main panel height on first display at 1366 × 768. With a 71 px intrinsic content height, layout took 17 and 23 ms, down from 97 and 84 ms. The focused heading for Run 326 stayed at y = 371 px. An 87 px estimate overstated the panel height by about 13%. The experiment used mostly empty Runs. Mixed content, narrow layouts and long labels still need verification before adopting this CSS.

Revert the catalogue hook, workspace, Session and Run components and translations together to restore the previous loading behavior. No data migration is needed.

## Live recovery during library loading

At `ff77535`, a delayed or failed Events or track library request could hide a running camera even when its Session was available. The [camera exercise](../frontend/tests/cameraSession.browser.mjs) holds each library response until a timed Run appears. It checks that settling the response keeps the same **End run** control, that home editing stays locked and that the explicit stop is the only write. After **Back to runs**, **Reload** recovers a failed library and restores focus to the exact Run.

Independent Chrome checks covered both orders of simultaneous failures, an empty or incomplete list, a delayed tracking job and a stop before the library responded. The Session error took priority in either failure order. The delayed job opened no video. At 360 px, switching languages and retrying by keyboard preserved the driver's focus, including a deliberate move to the language button.

For [recording A](#recording-checks) the baseline needed the Events response before the camera appeared. With a deliberately delayed response, the camera appeared after 2,995 ms on the baseline and 1,061 ms on the candidate, which opened before the response was released. These are single local observations. For B, the track library returned 503 and the first catalogue omitted the owner. The baseline needed **Reload** before Live opened. The candidate fetched the missing Session once and deferred the library retry until the driver returned home.

Both recordings used saved detections and simulated camera status. All 36 replay canvas hashes matched across six seeks per recording and three views per seek. The filter and Run focus survived the return. The replay checks issued no writes. No hardware was tested. Revert the workspace change to restore the previous loading order. No stored data or API changed.

## Camera status during Session recovery

In Chrome, hold the missing Session response for ten seconds. Count status requests during that window, excluding discovery. Change the simulated camera 25 ms after receiving a successful status response, then observe when the destination becomes visible in the DOM. The switch includes loading the camera UI. These are local observations, not latency bounds.

| Change | Status reads from `4432d49` → candidate | Visible response from `4432d49` → candidate |
| --- | ---: | ---: |
| Camera stops | 47 → 9 | 141 → 987 ms |
| Camera switches to a known Session | 46 → 9 | 505 → 1,298 ms |

The [browser exercise](../frontend/tests/cameraSession.browser.mjs) advances the clock across the 1,000 ms waiting interval and the 200 ms active interval. It also covers a stop followed by a successful detail response before the next poll. On the baseline, stopping 75 ms into the lookup and releasing the detail opened the device picker. A fresh status read now prevents opening the picker or changing the selection. Returning home still triggers its ordinary one-time discovery.

With a simulated JPEG source, two 2.4-second samples per build in baseline, candidate, candidate, baseline order each produced 11 status reads in preview and 11 on the timing board. The previews alternated between both supplied images and the board requested no frames. With each original recording and its saved detections, delaying the Session response by 2.5 seconds reduced status reads from 12 to 2. All 36 replay canvas hashes matched. The initial baseline seek on B timed out once. Both builds passed after the harness waited for decoded video before the first seek.

No physical camera was used. To roll back, revert the recovery component, workspace and shared read timer together. There is no change to saved data or capture commands.

## Live camera Session recovery

At `ca0dff3`, a simulated active camera with an empty catalogue left only the workspace header. With an unrelated Session the camera stayed on **Working…**. The [Chrome exercise](../frontend/tests/cameraSession.browser.mjs) now checks the exact timed Run, a 503 followed by a response for the wrong Session, keyboard retry, a stop during lookup and two successive Session changes. The browser cancels the superseded lookup. Independent checks covered a real 404, the ten-second timeout, both languages at 360 px and preserving the previous selection and search on stop. A known Session needed no detail request. A missing one needed one per attempt and no additional list read.

For recordings A and B, compare a normal launch on the baseline with recovery from an incomplete list on the candidate. Each opened the original recording with saved detections. All 36 canvas hashes matched across six seeks per recording and three views per seek. Switching languages kept the frame. Returning to the list restored the filter and focused the Run action. Both builds read the catalogue twice including the return. The candidate made one extra Session read per recording. Neither issued a write.

Camera state was simulated. Physical capture and new tracking results remain unverified. To roll back, revert the workspace change, recovery component and translations together. No catalogue migration is needed.

## Startup catalogue

At `f9b392c`, the workspace and job recovery could each read the complete Session list. In Chrome, a synthetic catalogue had 1,000 Sessions and one measured recording. The jobs response was delayed by 450 ms. Two runs per build in baseline, candidate, candidate, baseline order gave the same counts. Sizes count the JSON response bodies before compression.

| Startup | Catalogue reads before → after | Catalogue bytes before → after | Report reads per launch |
| --- | --- | --- | --- |
| Idle | 1 → 1 | 184,172 → 184,172 | 0 |
| Available link | 2 → 1 | 368,344 → 184,172 | 1 |
| Missing link | 2 → 1 | 368,344 → 184,172 | 0 |

The [startup exercise](../frontend/tests/startup.browser.mjs) controls which response arrives first, retries a failed catalogue, checks that Reload invalidates old links and confirms camera recovery cancels an outstanding video read. Independent Chrome checks exercised delayed account changes, a queue failure, both library failures, and camera recovery during queue, metadata and result reads. Each explicit retry read a fresh catalogue. When the replacement removed the link, the client made zero video requests.

With an orphaned job on [recordings A and B](#recording-checks), opening a report and returning used two catalogue reads in total, down from three. The return still read fresh metadata, kept the filter and focused the correct action. All 36 sampled canvas hashes matched using saved detections. The browser sent no writes. Camera and queue responses were simulated. Revert Studio and ActivityWorkspace together to restore independent reads. There is no storage migration.

## Return to a Run

At `29bec30`, returning from both a linked report and a saved timing journal lost focus and scrolled to the top. In Chrome at 1366 × 768, placing [recordings A and B](#recording-checks) after 34 empty Runs left the report button at y = 4,592 px on return. With [Run navigation](Architecture.md#returning-to-a-session) it had focus at y = 629 px in both cases. The filter survived. All 36 camera and car focus canvas hashes matched using saved detections, with no browser writes.

For a simulated timing-only Run 65 of 80, a delayed history summary moved the unfocused button from y = 8,226 to 8,413 px on desktop and from 10,390 to 10,578 px at 360 px wide. With the change, focus stayed at y = 367 px before and after history arrived at both widths. Recovering a camera in the same or another Session took precedence. Closing it did not refocus the earlier Run. A separate test moved focus to the language switch during a slow catalogue read and kept it there.

The [recording exercise](../frontend/tests/runReturn.browser.mjs) reorders identically named links and Runs, removes the target and substitutes a different Session with the same Run IDs. The [activity exercise](../frontend/tests/runActivities.mjs) checks a switched recording, saved timing and the end of a Live Run. A [simulated final write failure](../frontend/tests/timingFailure.browser.mjs) checked focus after a fresh catalogue read and reopening with Enter. Independent checks covered unavailable links, narrow Chinese layouts and mixed timing and recording actions. Phone widths used desktop Chrome and camera tests used simulated input. Revert the return target, its callers and the matching controls together. No persistence or API change is required.

## Lap selection and language

Chrome at 1366 × 768 ran the production builds in the order `a915b1f`, candidate, candidate, `a915b1f`. A simulated live car had 1,500 or 5,000 completed laps. Time includes script work through a forced layout read. The first-open column lists both observations. Other columns show median milliseconds across eight switches per language and ten changes in each direction at the selection limit. The test excludes painting, capture and network time.

| Laps | First opens | English to Chinese | Chinese to English | Select sixth | Deselect sixth |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,500 | 34.6, 32.6 → 21.4, 22.8 | 40.9 → 20.3 | 32.8 → 13.5 | 18.1 → 9.6 | 16.3 → 8.7 |
| 5,000 | 82.2, 83.3 → 57.2, 63.1 | 107.2 → 43.9 | 85.4 → 24.9 | 40.3 → 12.2 | 39.2 → 11.3 |

At 5,000 laps the [picker](../frontend/src/analysis/workbench/LapPicker.tsx) kept every native button and reduced descendant elements from 20,162 to 10,162. With six laps selected in two groups, 213 disabled attribute changes covered all 4,994 unselected buttons. The [browser check](../frontend/tests/longLaps.browser.mjs) uses native disabled state, including inheritance from a fieldset. At desktop and phone widths it verified keyboard traversal, deselection and exact accessible names. Chrome's `window.find` matched both `Lap 768` and `圈次 768` after the label and number were joined. The baseline matched only the number. Automatic scrolling from the browser's own search bar was not measured.

The [language observer](../frontend/src/locale/Language.tsx) checks label attributes and relevant text nodes and skips its own unchanged text writes. Eight snapshots in each of the main document and iframe matched the baseline, including protected names, form controls, dynamic changes and restoration. On [recordings A and B](#recording-checks) language switches kept the playhead in place. All 36 sampled camera and focus canvas hashes matched using saved detections. Revert the picker and its style together. The language observer can roll back independently. Neither change requires a data migration.

## Long Run comparison

Compared production builds in Chrome at 1366 × 768 using one simulated live car and 500-passage pages. The order was `6bb2a10`, candidate, candidate, `6bb2a10`. Each cell gives milliseconds before and after. The first column includes the two first opens for each build. Other columns give medians across ten reopens, sixteen toggles of the first lap and ten individual appends while focused on lap 768.

| Laps | First opens | Reopen | Select or deselect | Append |
| ---: | --- | ---: | ---: | ---: |
| 1,500 | 74, 87 → 32, 33 | 66.5 → 21.0 | 10.8 → 3.9 | 13.6 → 4.7 |
| 5,000 | 299, 289 → 89, 92 | 206.8 → 61.7 | 28.9 → 6.9 | 42.7 → 6.3 |

Timing starts at the button click or parsed journal response and includes a synchronous layout read after the DOM update. It excludes network time, camera capture and painting. The [picker](../frontend/src/analysis/workbench/LapPicker.tsx) still creates every button so keyboard and browser search can reach them. At 5,000 laps the median reopen time before the layout read grew from 45.5 to 58.0 ms. Most of the overall saving on open comes from skipping offscreen layout. Selecting the sixth lap still changes the disabled state across the list.

The [browser check](../frontend/tests/longLaps.browser.mjs) crossed the boundary from lap 768 to 769 and back. After lap 1,001 arrived and the car was renamed, the selection, focus and scroll offset stayed in place at 1366 and 360 pixels wide. In a separate two-car check, adding laps to the earlier car moved the scroll offset by the exact increase in height. The focused lap stayed at the same screen position even when the earlier group filled. The row tests cover shared Stints and roster changes. A 1,500-lap stop with a failed second page retained all laps and the selected trace through reassignment.

Selecting six laps in sequence requested six traces, down from 21. A failure on the second lap followed by retry yielded requests 1, 2, 2. Clear cancelled a delayed third request. A separate check delayed lap 3, added laps 7 and 10 and removed 7. Traces 3 and 10 appeared in order with their matching colors. Revert the picker, comparison hook and incremental row changes together. The journal and recording formats are unchanged.

## Live lap rendering

With `168f388` as the baseline, the [Run workbench](../frontend/src/analysis/workbench/RunWorkbench.tsx) now reuses completed lap statistics while the rows stay unchanged. The lap picker redraws when selection or race data changes. Current time, speed and identity warnings remain live. The comparison legend reads the latest name without requesting another trace.

An isolated production React build in headless Chrome rendered one car with 1,000 completed laps. After mounting, each trial issued 50 synchronous updates of current time, speed and review status. Three alternating trials gave these medians for the whole batch.

| View | Before | After | Work during the 50 updates |
| --- | ---: | ---: | --- |
| Overview | 16.7 ms | 11.3 ms | Completed laps scanned fell from 50,000 to 0 |
| Lap analysis | 175.9 ms | 2.8 ms | Lap button elements constructed fell from 50,000 to 0 |

The measurement excludes initial mounting, network time and camera capture. Button counts refer to React elements. The browser already kept its existing DOM nodes. At this stage the first render and adding a lap still built the whole list. See [Long Run comparison](#long-run-comparison) for the subsequent changes.

The production client with simulated camera responses kept focus through nine polls in 2.1 seconds. Selecting six laps disabled the seventh, clearing restored it, and the 1,001st lap updated the best and mean times. Renaming the car kept the selected lap, changed the legend and issued no extra trace request. The [activity fixture](../frontend/tests/runActivities.mjs) exercises a temporary name change during a two-lap comparison. Revert the workbench and row model together. The API and saved data are unchanged.

## Slow motion replay

In a production Chrome build the 20 fps fixture opened with one request each for metadata, results, the map and the preview. Four switches between overview and comparison issued no additional API requests. Opening took about one second in both runs.

The [playback loop](../frontend/src/analysis/workbench/playback.js) now skips a redraw when the frame is unchanged after the first tick. Five repetitions of four simulated seconds at 60 Hz yielded 21 instead of 81 overview redraws at quarter speed and 41 instead of 81 at half speed. Normal and double speed stayed at 81. The slider matched at every one of 241 ticks per rate. The count uses the live G canvas in the actual overview. It measures drawing work, not total CPU time.

[Playback tests](../frontend/tests/lapComparison.test.mjs) retain intermediate comparison readings, final-frame stop, explicit seeks, stepping and pause. Media events and direct user actions can still repaint the same frame. Revert the playback change to restore drawing on every accepted tick.

## Preview frame duration

The replay fixture exposed five failed preview requests. FFmpeg 7.1 encoded all 390 pictures of a 20 fps AVI, but OpenCV reported 20.0514 fps. The duration check rejected the preview. [Preview and conversion](../src/web/preview.py) now set each packet duration to one encoder tick after indexing the visible frames. Retaining both presentation and decode timestamps matters. A duration-only experiment advertised 901 pictures in A but decoded just 899. Forcing a constant output rate also failed on a trimmed clip with a timestamp gap.

[Regression tests](../tests/test_video_frames.py) cover 20 and 30000/1001 fps, last-frame reads and the existing 59-frame trimmed input. Both FFmpeg 7.1 and 9.0.2 decoded 901 frames in A and 1,800 in B and could seek to each final frame. The timing guard remains unchanged. To roll back, revert the frame clock and use the tested 9.0.2 encoder for new previews. Existing recordings and results require no migration.

On 9.0.2 the decoded picture sequences in both previews matched the previous implementation byte for byte. With 7.1 all three Chrome fixtures passed, including replay without the original five errors.

## Attendance update

Compared with `9897ac7`, [Attendance](../src/domain/practice.py) sorts each frame once and shares the same immutable observations across scoring, matching and admission. Conflict resolution filters out unrelated claims before comparing appearance. A nearby alternative still permits two cars to keep their identities. The [boundary test](../tests/test_practice.py) moves that alternative one pixel and reverses detection order.

The update method went from 99 lines to 20. The file grew by 20 lines. In 44 deterministic scenarios, 884 frames matched the prior track state, output order and expiry behaviour, including reversed input. Both original recordings in automatic and manual modes, the masked exit in B, 95 cached controls and 101 artificial occlusions matched the baseline. Reverting this refactor requires no data changes.

## Live workflow refactor

Baseline `1d6e1f8`. Vehicle changes build the assignment, confirmation and undo payloads. The library computes car statistics once per data snapshot and keeps selection in a set. [Camera state](../frontend/src/live/cameraState.ts) owns status text, manual picks and selection geometry. The preview hook owns decoding and releases each bitmap even on cancellation. Camera commands recheck session identity under the lock. A bulk assignment validates the catalogue and prepares its tables once, retaining the per-Stint revision, overlap and ownership checks.

The TypeScript syntax tree showed the longest function in LiveCamera.tsx falling from 978 to 393 lines and the deepest conditional expression from eight levels to two. PracticeHistory.tsx went from 553 to 87 lines for its longest function. Extracted components and types add 317 production source lines overall. This change targets repeated work and nesting. The general Workspace and ActivityWorkspace components remain separate follow-up work.

* `python dev.py changed` on the frontend stages passed 108 Node tests and the production build. The backend stage passed 95 selected tests, including one schema preparation for a 12-Stint batch and lock release after command failure.
* `python dev.py browser` passed both Chrome exercises including the photo, drag, undo and reload workflow. The separate 250 and 1,000 Stint fixtures both returned to 17 elements after collapse. These tests use simulated camera input.
* Replayed both recordings with the same frame ranges and clock as above. The automatic observations, Stints, laps, manual and offline payloads and suggestion counts matched the saved baseline. Undo restored both recordings. B still has no complete lap under this finish.
* Roll back the three changes in reverse commit order on a clean branch after stopping capture. No stored video or timing data needs conversion.

## Suggestions off the track

The [limit check](../src/core/drivable.py) admitted a camera point without a floor position. That was meant for frames that could not be aligned, but a point above the horizon has no floor position either. On IMG_0159, 0164, 0169 and 0170 this left 12 to 30% of the picture open, with the windows and the upper part of the tree in it. A tree light in IMG_0164 was offered as a car. Such points are now outside the limits.

A score alone cannot separate the two groups. On eight clips with 17 frames each, false detections off the track scored up to .98 and real cars down to .91. Without limits a minimum of .95 keeps 148 of 152 cars and 7 of 28 false detections. With limits the minimum stays at .90, because every remaining detection inside them was a car.

An outline that follows the mat instead of its convex hull was tried and dropped. It had about 30 points instead of 10, still enclosed the post beside the far bend and removed little floor. In Live, the first 30 s of six clips with one car each gave one Stint per clip, so passing noise at that post did not become a car.
