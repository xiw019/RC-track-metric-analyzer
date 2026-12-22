# Continuous practice timing

See [Vehicle identity and storage](IdentityStorage.md) for current return matching, Session entries, the SQLite writer and the latest verification. The original timing implementation and measurements below describe the P0.4 baseline.

## User contract

Open Thursday practice at A Track, choose the camera, confirm the visible racing area and a single finish gate. Enable automatic timing once. Leave the system watching an empty track. Two cars can join at different times. One can change batteries while the other keeps running. Come back later to see each outing and its laps. Ending capture closes open activity and releases the camera. Reopening the same Session preserves history. Only an explicit action turns on the camera.

An Event remains optional. The Session represents the visit. A Run spans continuous activity across the circuit. A Stint represents one car on track in that Run. A Lap belongs to one Stint. A video file can end within a lap. A video boundary never changes a lap number. An empty visit needs no artificial Run. Driver identity remains unknown until assigned independently.

## System boundaries

```text
Desktop Session
    Live controls and saved results
        Desktop API and exclusive camera lease
            Capture worker
                FFmpeg input → timestamped pictures → preview and optional clips
                Visual detector → observations → practice rules
                Practice rules → durable transitions and sampled positions
            Owner catalogue → Run and source bindings
            Timing queries → Stints, laps and corrections
```

Keep the observation contract small. Supply monotonic capture seconds, image bounds and optional appearance evidence. Use the camera clock for elapsed time. Keep wall time for display and recovery. Image coordinates refer to the normalized preview. Never infer metres from pixels. A future transponder supplies crossings and a stable tag. External telemetry must declare clock alignment. Neither requires a camera or a dummy video. A Digital Track revision remains optional. Camera marks are local to a view. Registration needs its own validation.

Keep the catalogue document compact. Store additional measurements in owner scoped SQLite tables keyed by Session, Run and Stint. Create the catalogue Run and timing entry in one transaction. Use an independent recording view for every completed clip that belongs to a Run. Commit transitions and completed laps immediately. Flush buffered coordinates about once per second. Keep only recent frames, active tracks and recent lap summaries in memory. Do not grow a list of timestamps for the whole day. Query historical results separately from preview polling.

Never recycle a Stint identifier. A transient observation track may disappear. A vehicle may return and acquire another Stint. Reuse identity only on distinctive evidence with a unique match. Same paint alone is insufficient. Corrections can move a closed Stint to another vehicle or give it a fresh identity. Retain measurements and an audit trail. Reject conflicting assignments and stale edits. Treat camera times as provisional practice results. Keep offline analysis and exports independent.

## Implementation order and acceptance

1. **P0.1 · Durability.** Add the journal, media writer and restart handling. Use data only for minimal storage, activity clips with a short lead and tail for replay, or continuous video including empty periods. Rotate at two minutes. A completed file must survive a failed link. Preserve incomplete files for inspection. Verify interrupted writes, replayable segments and bounded queues. A disk failure must be visible.
2. **P0.2 · Attendance.** Confirm sustained movement inside the chosen area for about one second. Ignore isolated noise. Keep stopped cars visible. Predict only short interruptions and abstain when candidates conflict. Retire a missing car after about twenty seconds. Demonstrate entry, occlusion, removal and empty standby with deterministic inputs.
3. **P0.3 · Timing.** Open a shared Run on first admission. Close each Stint independently. End the Run once the track stays empty. The first reliable passage arms timing. Interpolate subsequent passages across the finite gate in a consistent direction. Skip discontinuities, impossible jumps and uncertain observations. Test overlapping Stints, reverse passes, camera interruptions and media boundaries.
4. **P0.4 · Identity and use.** Remember distinctive vehicles within the Session. Prefer a new provisional identity on doubt. Add correction and history controls. Wire automatic timing into the existing desktop picker, marks and preview. Verify restart, language switching, isolation, source linking and stop while preview is active. Retain manual timing.
5. **P1.1 · Live board.** Surface last save time, camera health, storage budget, confidence and recent exits. Verify bilingual keyboard use at compact and large sizes. Keep current controls as fallback.
6. **P1.2 · Session dashboard.** Aggregate by vehicle and Stint. Support filtering and reviewing suspicious laps with video. Reconcile totals against the journal after corrections. Hide the dashboard independently if needed.
7. **P1.3 · Concurrent review.** Move capture ownership outside the active screen. Page historical reads and prevent destructive edits during capture. Prove slow playback cannot block timing. Fall back to exclusive capture.
8. **P1.4 · Endurance.** Run eight to twelve hours on actual hardware. Measure memory, CPU, disk growth, ingest delay and lap error against an independent reference. Exercise repeated disconnection, sleep, low disk, abrupt process exit and restart. Record wrong associations and missed cars separately. Keep the feature experimental until measured.

## Timing board

Automatic capture publishes a small optional `timing_health` object on the existing status poll. The board uses the active Stint's own counter, best and recent lap, independently of the Run overview. No history scan or extra request is needed for these fields. Switching views pauses JPEG requests and keeps capture running. Reopen the camera view to choose vehicles. Ending capture, losing setup or a terminal timing failure takes precedence over the board.

* `saved_at` is Unix wall time after a successful measurement transaction with positions, laps or a closure. The first save is unknown until confirmed. Queue submission, failed writes, photos alone and empty flushes do not advance it. Camera time still determines every lap.
* `free_bytes` is the available space on the catalogue volume, cached for five seconds outside the frame lock. Zero is distinct from an unavailable reading. This value does not predict remaining video duration.
* `exits` lists up to three recently closed absent Stints during this capture, newest closures first. Repeated entry numbers are allowed. Reconnection preserves these summaries. Track loss, brief occlusion and a failed close do not count as departures.
* Processed frame rate below 10 fps warns of unreliable timing. More than one second since a processed frame suppresses live times, as do disconnection and failed status reads. Identity review and a missing observation are independent signals. Neither is a calibrated probability.

For fallback use **Back to camera** or Escape. Stop capture before reverting the board change. The fields are additive and no database migration is required.

## Session dashboard

After capture, expand **Session dashboard** to compare cars across Runs. The dashboard, practice history and vehicle library share one on-demand identity snapshot. Group by the corrected vehicle ID and keep each Stint's original ordinal. Apply Run and review filters before computing the count, minimum and mean over completed laps. A car with zero laps remains visible. Assignment and undo replace the shared snapshot. No separate totals are persisted.

Selecting a lap requests a manifest at `/api/practice/{key}/runs/{run}/laps/{stint}/{number}/video`. Each part carries a source ID, inclusive start and exclusive end in file seconds, and an offset in lap seconds. Appending the source ID serves the verified original MP4 with range support. The viewer limits playback to the lap. Media requests repeat ownership, linkage and file checks. Only saved, untrimmed practice recordings with the original frame count and writer clock qualify. Rotation tolerates one frame of rounding. Ambiguous overlaps are excluded. With incomplete coverage the viewer labels the gap and leaves part selection to the driver.

Close this panel to use practice history alone. Stop capture and revert the dashboard commit to remove the additive routes and UI. The journal needs no migration.

## Concurrent review

The capture shell keeps the same camera control session, status poll and stop action while switching between camera, timing board and Session laps. Review is available during automatic timing with or without a named Live Run. It suspends the JPEG stream. Setup, manual recording and failed timing retain their existing controls. A failed history request leaves the last page readable. A timing failure replaces review with the recovery screen.

`GET /api/practice/{key}/laps` reads committed laps newest first, across the owner's visible Runs. The optional exclusive `before` cursor follows passage insertion order across camera clock resets. The default page is 25 rows. The maximum is 100. One extra row establishes whether another page exists. Each row includes the current car number, optional name and the Run, Stint and lap keys for playback. The view remembers only the current page and return cursors. Each return cursor pins the first lap of its page while new arrivals accumulate. **Latest laps** starts over.

Media reads use the [saved lap checks](#session-dashboard) outside the catalogue transaction. A change of lap, page or screen aborts the old lookup and releases the video source, including a pending byte range. The player is inline to keep camera warnings and stop controls available. Existing capture guards cover moving the active Session or any of its Runs to Trash, changing identities, deleting vehicle photos and editing training labels. Return to the camera for exclusive capture. To remove the feature, stop capture and revert this change with its client and server together. No migration is required.

## Recovery and rollback

Close open Stints at the last durable observation on interrupted capture. Preserve completed laps. Never bridge a clock reset or camera outage. Restart monitoring explicitly in the same Session. Retain previous runs, clips and vehicle assignments. A software rollback starts with stopping capture and copying the entire user library while Studio is closed. Revert dependent commits in reverse order or return to `668f03e`. Older builds can display ordinary Runs and linked recordings but ignore the extra timing tables. Keep the database and any unlinked files for a later recovery. Never delete recordings as a rollback step.

Run targeted tests after each step. Before integration run the full local release checks, compare the three private CPU baselines and exercise the automatic path separately. Offline equivalence cannot establish live identity accuracy. Keep captures and local results out of Git.

## Trying the branch

This is an experimental desktop feature. The published 0.4.13 build has manual timing. Use the branch in a development workspace with an isolated library.

1. Open a Session and choose **Live camera**. Under **Timing mode** choose **Automatic · data only** (default), **Automatic · timing and car photos**, **Automatic · driving clips** or **Automatic · all video**. A phone uses the existing RTMP option. The local Windows path uses DirectShow without opening a listener.
2. Open the chosen camera. Check the preview before arming. Draw **Track area** around the driving surface, excluding spectators and the pit table. Save the area and mark the two ends of **Finish line** across a single lane. Recheck saved marks whenever the view changes.
3. Choose **Start automatic timing**. A car needs about one second of consistent movement. The initial passage can arm its clock during confirmation. The board shows up to eight recent laps and a total for each active car. A missing car drops off the board after two seconds. After twenty seconds without a sighting its Stint closes. The last departure closes the Run. Monitoring continues until stopped.
4. Choose **End automatic timing**. Open **Practice history** in the Session. Expand a Stint and choose **Assign car** to group it with a known vehicle or choose **New car identity**. A correction moves the entire Stint. The server rejects overlapping assignments inside the same Run. Choose **Confirm car** to keep a flagged number. **Joined tracks** counts linked observation segments. Changing an identity cannot repair a missed crossing.
5. Use the normal recording view for offline analysis of a saved clip. Activity mode keeps up to two seconds before admission and the absence interval after driving. Full video also keeps idle footage in the video library with a Session entry in the clip table. Idle footage creates no empty Runs. The replay stream is silent H.264 at 1280 × 720 and 30 fps. The clock uses input timestamps before replay conversion.

## Code and storage map

* [Appearance memory](../src/domain/livery.py) preserves trusted views through a gap in an open Stint. The [learning plan](IdentityStorage.md#continuous-learning-plan) separates this live memory from future library recognition and model training. See [replay results](IdentityStorage.md#live-learning-verification) for ambiguity and recovery limits.
* [Attendance and Gate](../src/domain/practice.py) take observations in capture order. [Discovery](../src/live/discovery.py) samples a background from nine initial pictures. Moving components inside the polygon supply bounds and a palette. Motion, a short appearance history and separation between competing observations govern association. Limit each picture to twelve candidates. Prefer an extra identity when the evidence is ambiguous.
* [Practice](../src/live/practice.py) coordinates admission, Stint clocks and recent results. Rejoining a closed Stint requires a unique profile with two prominent hues and compatible size. It creates a fresh Stint with the same vehicle number. A plain body receives a provisional number. False matches and fragmented tracks remain possible.
* [Continuous](../src/live/continuous.py) runs on the receiver thread. No HTTP request drives the clock. The [session](../src/live/session.py) retains one automatic preview and at most 120 recent timestamps. FFmpeg drains timestamps in order. [Clips](../src/live/clips.py) has a bounded lead buffer. A failed video write falls back to timing only and raises a warning. A journal failure stops timing. Reconnecting a camera starts a new clock. A process restart requires explicit camera access again.
* [PracticeStore](../src/web/services/practice_store.py) adds practice_runs, stints, passages, positions, assignments and practice_clips to the owner catalogue. The Run and its first Stint commit together. Positions are observed boxes in preview pixels. Durations are seconds. Each accepted lap commits with pending samples. Capture time can restart in a later Run. No velocity or distance in physical units is inferred. A clip is reserved before encoding and renamed after closing. Recovery retries transient link failures and isolates unreadable files for inspection. The live view lists unlinked clips without blocking timing.
* [Desktop routes](../src/web/routes/live.py) accept an optional automatic policy on POST `/api/live/start`. Omit it for manual recording. PUT `/api/live/marks` precedes POST `/api/live/arm`. GET `/api/live` returns the board. POST `/api/live/stop` ends monitoring. Automatic timing rejects discard. GET `/api/practice/{key}` returns history for visible Runs. PUT `/api/practice/{key}/{stint}` accepts the previous vehicle and a target vehicle or null for a new number. Session deletion is blocked during capture. Trash and restore keep existing measurements keyed to the original Run.
* The [camera picker](../frontend/src/live/CameraPicker.tsx), [preview](../frontend/src/live/LiveCamera.tsx) and [history](../frontend/src/live/PracticeHistory.tsx) use the existing activity workspace. P1 owns the dedicated board, large history pagination and background review.

## Verification record

**P1.3 at coordinator baseline `9f78980`.** The [isolation tests](../tests/test_live_review.py) check owner and Trash boundaries, cursor bounds, a newly inserted lap, corrected names, read isolation before commit and edit conflicts. A blocked media probe stayed pending while the camera processed 151 synthetic frames and the timing writer committed a lap. A separate temporary journal with 100,000 laps returned 25 rows in median times of 0.93 ms on the first page and 0.78 ms on a deep page. Placing another Session's 100,000 rows ahead of the first page increased that median to about 17 ms. The reverse passage scan skips unrelated records. These figures describe one local test.

The [Chrome tests](../frontend/tests/liveReview.browser.mjs) held a refresh request open during an oval camera Run. The same Run continued reporting status and ended while the request was still held. A second fixture used simulated camera status and real saved video. It checked failed reads and retry, page navigation, switching laps while a media range was pending, Escape and focus, compact Chinese controls and storage failure. Chrome cancelled the old media request when switching laps.

The two recordings described under P1.1 ran with an independent reader walking three-lap pages during capture. A completed 217 read cycles and showed 16 laps before stopping. B completed 411 cycles and stayed at zero laps. All 451 sampled board snapshots, per-frame observations and final journal measurements matched. In a separate shared Session, B ran twice after A, once alone and once with a background reader opening 121 verified lap segments from A and decoding four frames per probe. B's observed boxes matched across all 1,800 frames and A's 16 laps stayed intact. Median and 95th percentile callback time went from 8.45 and 11.99 ms to 9.14 and 13.32 ms. The maximum went from 81.83 to 97.57 ms. This unpaced, sequential comparison cannot isolate the cost of decoding from other machine load. Physical camera endurance remains open.

**P1.2 at coordinator baseline `cc84e3a`.** The [media tests](../tests/test_practice_video.py) cover two actual MP4 segments, byte ranges, a wrong frame rate, gaps, overlaps, missing or replaced files, invalid links, owner boundaries, Trash and reassignment. The [Chrome exercise](../frontend/tests/runDashboard.mjs) covers combining multiple Runs, filtering flagged Stints, a zero-lap car, keyboard focus across file changes and Escape, restart, a partial lap and a data-only lap. Moving a one-second lap onto a car with three laps changes its best time from 2 to 1 second and its mean from 4 to 3.25 seconds. Undo and reload restore the original totals. The compact layout was checked at 360 × 800 in Chinese.

Using the two private inputs and gate described below, the same 451 sampled snapshots matched. A produced 11 Stints and 16 laps. Each lap had complete video coverage and decodable frames near both boundaries. B retained 30 Stints and zero laps, so it exercised empty totals only. Each input was checked before reassignment, after moving one Stint to a new identity and after undo. Dashboard groups, Stint counts, lap counts, minima and averages agreed with independent SQLite aggregation across all six snapshots. A moved three laps and B moved none. This checks bookkeeping and replay continuity. It does not measure ReID accuracy or hardware endurance.

**P1.1 at coordinator baseline `f07facc`.** The [writer and capture tests](../tests/test_timing_health.py) hold an asynchronous transaction before commit, reject photos at a zero limit, fail a close, simulate unavailable storage and exercise departures, gaps, reconnection and manual capture. The [Chrome exercise](../frontend/tests/timingBoard.browser.mjs) uses the oval camera fixture for the initial save and Run continuity. It injects status values for delayed frames, missing observations, repeated exits, low frame rate, zero free space and a failed poll. Keyboard checks cover both languages, a settings dialog, restoring focus and returning to the same Run. Local inspection covered 360 × 800, 1366 × 768 and 2560 × 1370.

The two private traffic recordings were decoded in order with OpenCV and fed directly to the automatic Live frame callback with the original input clock, all cars, continuous clips and photo limits of three and zero respectively. The gate was at x = 490 from y = 495 to 715. A used the marked racing polygon and B the full image. Every sixth input frame was compared against the same callback at baseline. All 151 and 300 snapshots matched for cars, elapsed time and tracking state. The full 901 and 1800 frames also matched existing observations, Stint boundaries, lap durations and retained photo digests. A had 11 Stints and 16 laps. B had 30 Stints and zero laps in both builds. These comparisons establish continuity only. Physical endurance and accuracy against an independent reference remain open.

The branch starts at `668f03e`. The original offline CPU regression covered 2362 samples and four laps on 0174, 4266 samples and thirteen laps for the white car and 1614 samples with two laps each for the Hong Kong pair. The private comparison uses copies and checks the source digest, normalized tracking and export bytes, bird view JPEGs, trash recovery and a reopened Session.

For the separate automatic replay at `ac2f010`, replace only the Windows input arguments with FFmpeg file input. Use an isolated catalogue per recording, the existing finish endpoints transformed to the padded preview and a manually marked polygon around the track. Start with data only. Stop after EOF before the reconnect attempt. The program received no initial car boxes. Match provisional IDs to reference trajectories by counting time aligned centres within 24 preview pixels. Review every lap rather than accepting a matching count alone.

* 0174 produced one Stint and four laps in 15.2 seconds. The displayed durations were 5.335, 5.172, 5.368 and 5.350 seconds.
* The white car produced one Stint and thirteen laps in 27.4 seconds. The largest difference from the corresponding offline duration was below five milliseconds at displayed precision.
* Hong Kong produced nineteen Stints across the field. The green reference matched vehicle 3 at 1418 samples and the red reference matched vehicle 5 at 1448 samples. Green recorded 10.199 and 11.616 seconds. Red recorded 12.893 and 10.123 seconds. Processing took 12.8 seconds. Other cars and short fragments were present. Only the two selected cars have offline reference laps. Do not count nineteen distinct vehicles or infer field accuracy from this check.
* The initial replay lost early crossings and confused colours during close passes. Keep the regression for provisional gate clocks, paint decay and ambiguous contact in [practice tests](../tests/test_practice.py). The [camera suite](../tests/test_windows_camera.py) exercises synthetic media, actual FFmpeg capture, saving before Stop, restart behavior and corrections. [Chrome](../frontend/tests/runActivities.mjs) exercises both languages, preview cancellation, automatic entry and assignment.

The automatic and offline paths have different time sampling. Offline results remain the compatibility reference. These tests do not establish absolute timing accuracy or performance on a physical camera.

### Recovery, load and compatibility

On the final branch code, the original CPU checks again matched the three stored references. Timings for the offline jobs were 26.27, 18.71 and 21.25 seconds against 24.48, 16.82 and 21.25 at baseline. Other checks ran concurrently, so these individual timings do not establish a performance change. The displayed automatic durations differed from corresponding offline results by at most 1.18 ms for 0174, 3.64 ms for white, 0.74 ms for green and 0.41 ms for red. These differences measure agreement with the earlier software, without an independent transponder.

A separate two car simulation advanced 1800 seconds of capture time at 20 Hz. It wrote 71960 positions and 596 laps to an 8044544 byte catalogue. Python traced allocations for the timing loop were 92911 bytes at 100 seconds and 94575 at the end. This accelerated test excluded the decoder, visual detector, native allocations, video encoder and UI. A separate child process exited abruptly after one committed lap and one buffered position. Two desktop API restarts preserved that lap exactly once, marked the Stint interrupted and left the camera off. The buffered position was lost as expected.

A comparison against the desktop OpenAPI document at `668f03e` found all 54 existing path definitions intact. Of 34 previous schemas only LiveStart gained the optional automatic policy. Three desktop routes were added. The branch changes no existing offline tracking, ReID, projection or telemetry algorithms. Local tests did not exercise a physical camera, actual power loss, prolonged disk exhaustion, a full practice day, CUDA, macOS or an installed desktop build.
