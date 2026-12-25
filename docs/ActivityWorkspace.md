# Activity workspace

This guide covers the experimental Run workspace. Use a disposable library. See [architecture](Architecture.md) for the data model and [the checklist](ProjectChecklist.md#application-reorganization) for verification.

## Review an outing

Select **Open run**. A single available recording opens its editor. If several recordings still need setup, select one under **Sources**. A timed Run opens its lap list. A Run with multiple measurements shows **Timing source**. Selecting a result previews it. Only **Use this result** replaces the official choice. Session standings count one result per Run.

1. Select a car or open **Lap Analysis**. The last lap selected sets the context for video and corrections. Other selected laps remain in the comparison.
2. Choose **Replay camera** to open a video. A known time offset or a shared recording keeps the playhead aligned. A camera without a clock mapping plays independently. Choosing a camera leaves the timing result unchanged. Select **No video** to release the player.
3. Choose **Review identity**. Check the car, lap time and scope before changing the assignment. Every lap of that recording track or Live Stint moves together. The change saves immediately. During capture, wait for timing to stop. Use **Undo assignment** before closing a Live review. Recording assignments retain their undo history after reopening.
4. For several recording fragments, use **Vehicle assignments**. Select all matching tracks, then choose an existing vehicle or create one. A vehicle name can be reused across Sessions. Each Session keeps its own number. If another window edited the vehicle, refresh the directory before trying again.

## Start with a video

Drop one video on the empty workspace or the Session list, or select **New session from video**. Studio creates **Session 1** in an empty catalogue, uses your local date and opens **Run 1**. The suggested number starts at the current count plus one and skips occupied names. Use **Edit session** to set the name, track or Event.

Track recognition is automatic. A new recording is scanned once when its setup opens and a Live Run is scanned from its first usable picture. One [track notice](../frontend/src/TrackNotice.tsx) reports the outcome in the setup, the analysis and the Live camera. A recording is recognized when its saved calibration has four corners. A Live view is recognized while its status reports a `ready` track. Without a track only lap times and lap counts are available.

Drop the next video on the open Session or choose **Add run from video**. Studio saves the next Run and its source together. If someone edits the Session during upload, reload it and check the Run list. The uploaded recording is available through **Link video**.

To choose an interval, select **New run** in the existing Session. Open **Link video**, choose the recording, check the interval and select **Add source**.

## A Thursday at A Track

1. On the **Sessions** home page, choose **New session**. Create **Thursday Practice** with the local date and venue. Leave Event and map empty. If several Sessions belong to a race meeting, give them the same Event.
2. Choose **New run** once per outing. Leave the name blank for **Run 1**, **Run 2** and so on, or enter a name such as Warmup. Each Session numbers new Runs by their position and skips names already in use. Reordering leaves saved names intact.
3. Choose **Link video**. Upload a clip or select a recording in the library. Both frame bounds are inclusive. A continuous video can supply several Runs. Add another link to the same Run for a second camera.
4. Choose **Open run**. For a particular measured camera, choose **Open report** under **Sources**. Expand **Sources** for the filename and frame range. When several sources share a Run, choose one from the expanded list. The report selector switches between available sources in this Session. Press **Esc** in a live report to return to the Session.
5. Open **Track library** and create a Track and Layout. Select a Run with saved Track Limits and choose **Review outline**, or start with **Draw map**. Adjust corners and exclusions in metres. Leave tile spacing blank on carpet or asphalt. Choose **Publish revision**. To correct an existing version use **Edit map**. Earlier revisions remain available.
6. Edit the Session and select the published map. Choose **Align camera**, then pick a calibrated Run source. Click a visible ground landmark on the camera image and the matching point on the map. Space at least three pairs widely. Use **Add fit point** for additional pairs. Reserve one or more different points for checks.
7. Choose **Preview alignment**. Review the overlaid outline, individual errors and scale difference before choosing **Confirm alignment**. Repeat for each camera. Closing without confirmation leaves the previous registration intact. If the map cannot be identified confidently, continue with ordinary Run analysis.

Create and save actions persist metadata. An unsubmitted form is a draft. The latest successful tracking result belongs to that Run source. Reopen it with **Open report**. Export CSV or JSON before replacing measurements you want to keep.

## Delete and restore

Select the bin beside **Edit run** to remove one outing. Use the bin beside **Edit session** to remove the Session and every Run currently inside it. Check the name, date and count before choosing **Move to Trash**. **Cancel** and **Esc** leave the catalogue unchanged. Finish or cancel any tracking in the selected records first.

Choose **Undo** to reverse the latest move. For older items, open **Trash** at the top of **Sessions** and choose **Restore**. This works after a restart and when the active list is empty. If you removed a Run before removing its Session, restore the Session first and then the separate Run.

Restoring keeps the original source links, camera setup and measurements. Videos remain in the library throughout. There is no automatic expiry or permanent deletion, so this operation does not reclaim disk space.

## Trash verification

The baseline is `ab86fed`. [API checks](../tests/test_activity_api.py) exercise owner isolation, active tracking, concurrent removal, stale versions, missing parents and database failures during both operations. [Chrome checks](../frontend/tests/runActivities.mjs) cover confirmation, cancellation, immediate undo, restoration after reload and an empty catalogue. The narrow layout was checked at 390 pixels in Chinese.

Three private CPU recordings reproduced 9856 samples and 21 laps. Restoring each Run separately and restoring the whole Session after restarting the server preserved the exact recording, track, result, CSV and JSON bytes. An older catalogue copy opened without writes and passed SQLite integrity checks after 110 removal and restore cycles. The existing 42 Studio and 46 compatibility API paths were unchanged.

To roll back, restore needed entries first. Revert the interface commit `8d17a87` before the service commit `d25cc44`. Older builds ignore the new table. Keep the database and working directories together so a build with Trash support can still restore outstanding entries.

## Boundaries and identity

```text
Event (optional)
    ActivitySession       local date, kind, venue, optional TrackRevision
        Run               ordered outing
            SourceLink    original asset, optional interval and clock offset
                RecordingView    independent setup and derived files

DigitalTrack
    TrackLayout
        TrackRevision     immutable metric outline and provenance
```

* [Activity values](../src/domain/activity.py) contain no database, video or web dependencies. A participant owns its selected laps. Another camera alone contributes no laps. An unknown clock offset stays unknown. The domain can describe timing and telemetry inputs. The current editor accepts video.
* [Activity routes](../src/web/routes/activities.py) expose Events and activities. Each edit includes the current version. A conflicting write returns HTTP 409. Reopen the record before editing again. [Catalogue transactions](../src/web/services/activity_catalogue.py) save the Session and a new recording binding together. Retrying the same link on the same unchanged recording and interval returns its existing view.
* [The workspace service](../src/web/services/activity_workspace.py) creates a clean working folder per link. A matching file name grants no calibration, timing line, projection or measurement. Confirm a camera registration or set up the view explicitly. [The recording store](../src/web/services/recording_store.py) resolves a view to the original media. Tracking uses source frame indices and writes to the view. Two links can share video bytes while retaining separate measurements.
* Participant observations live in result files. The workspace uses `/api/activities` and `/api/events`. Old ZIP archives remain on disk outside the API.
* [Track storage](../src/web/services/track_library.py) assigns successive revision numbers within each Layout. The [publication API](../src/web/routes/track_library.py) accepts a metric outline with optional holes and tile spacing or a calibrated recording with Track Limits. The latter records the calibration digest and source stamp. [The UI](../frontend/src/activity/TrackLibrary.tsx) publishes from a Run source and previews saved outlines. A Session pins one revision from its own library.

A pinned outline identifies the intended layout. Each [manual registration](DigitalTrack.md#implementation-contract) belongs to a specific source and revision. It supplies neither synchronization nor a shared distance axis. Inspect each source independently.

## Storage and recovery

Each owner has a directory under `users`. The development branch uses [run-library-v6.sqlite3](Architecture.md#session-and-run-ownership) for Events, Sessions, Runs, sources, timing and identities. The Track library stays in `tracks.sqlite3`. The first launch opens an empty activity list even when an earlier experimental database exists. No old catalogue is imported or converted. Original media can be linked again. Each new link owns `studio/{link_id}` and starts without earlier reports.

Recording availability uses the filename, byte count and modification time. A replacement preserving all three fields may evade detection. Treat a missing source as unavailable for playback. Restore the original media before opening the Run. A broken catalogue must never trigger a library reset.

Stop the application and wait for workers to exit before copying the entire data directory, including both databases, any journal files, media, studio folders and snapshots. Test restoration on a separate copy. Do not restore one catalogue independently of the other. SQL rollback protects the catalogue. A process killed before link publication may leave an unreferenced folder. Preserve it for inspection.

To roll back this experiment, run `5186a9e` with a copy of the original library. Keep the complete experimental library to reopen the new Runs on this branch.

## Run import verification

Changes `3c98713` and `d2d2dc9` follow baseline `389fc05`. On Windows, `python dev.py api` passed 75 tests. The full check passed 289 Python tests, 96 frontend tests, TypeScript and the production build. Both Chrome exercises passed.

* [API coverage](../tests/test_activity_api.py) includes transaction failure, isolation between owners, reopening, rejecting a raw asset ID and excluding archive routes. Upload and catalogue publication are separate operations. If publication fails, reuse the uploaded file through Link video. Check the list before retrying a create request after a lost response.
* [Activity checks](../frontend/tests/runActivities.mjs) exercised both drop targets, separate results, a pinned map and both languages. Session widths included 390, 1080, 1366, 1440 and 2560 pixels. [Workbench checks](../frontend/tests/runDesk.mjs) covered four viewports and 2412 telemetry values.
* Private CPU runs on isolated copies of 0174, the white car and the Hong Kong pair reproduced 9856 samples and 21 laps. CSV and overhead JPEG bytes matched. Raw and JSON comparisons normalized only the view ID and generated image URL. No previous tracks were adopted.
* The earlier Session home trial took 30.65, 25.60 and 31.40 seconds. Without copying alignment, tracking through export verification took 44.11, 39.10 and 38.55 seconds. Reusing a private projection cache for whole sources brought these times to 27.32, 25.48 and 31.41 seconds. These single trials exclude upload and linking.
* A separate empty catalogue check verified the first drop, duplicate event suppression, rejection of multiple files and reopening after reload. Private Chrome checks covered three Runs, automatic detection, manual selection, a rejected switch, reloading an active job and cancelling it. Cancellation preserved the previous result bytes. Opening the three Runs triggered one initial limits check. Five further report cycles produced no writes and left no mounted iframe. Collected heap changed from 5.11 to 5.36 MB. This brief check cannot exclude slow leaks.
* Remote CI, CUDA, macOS, installation, prolonged load and physical accuracy were outside this check.

For rollback, stop Studio and copy the entire library. Run `389fc05` on a verified copy and rebuild the frontend. It understands the saved activities and link IDs. The application does not delete historical data or migrate its schema.

## Session home verification

The development preview at `4078518` builds on `44b0a46`. The original Chrome exercises passed at baseline. The revised suite passed 286 Python tests and 95 frontend tests, TypeScript, a production build and both Chrome exercises on Windows.

* The [activity exercise](../frontend/tests/runActivities.mjs) checks idle launch and refresh with recordings already present. Neither should open a recording. It covers two Sessions, multiple links in a Run, saved report defaults, search, independent source selectors, direct import and a pinned map. Both languages were exercised. The Session screen was checked at widths of 390, 1080, 1366, 1440 and 2560 pixels.
* The [workbench exercise](../frontend/tests/runDesk.mjs) verified 2412 telemetry values, playback, archive review and keyboard navigation. A private Chrome run also checked automatic detection, manual selection, cancellation and recovery from a rejected request. The previous desk stayed usable. Reloading during a real linked job restored Run 3. Cancellation preserved the original tracks byte for byte.
* Private CPU tracking on copies of 0174, the white car and the Hong Kong pair reproduced 9856 vehicle samples and 21 laps. Original results and exports matched the reference data. Linked CSV and overhead JPEG bytes matched exactly. Raw and JSON comparisons normalized only the view ID and generated image URL.
* Revisiting an existing outline no longer submits a redundant calibration request. A view with neither an outline nor a previous check still received its initial limits check. Repeating the three Run review produced zero writes.
* Chrome heap after collection went from 5.64 MB to 6.88 MB over one private desk exercise. This short sample cannot rule out slow leaks. Windows logged four connection resets during the private preview. The checks completed and the test servers stopped. CUDA, native packaging, macOS and prolonged load were outside this run.

To restore the prior navigation, revert `4078518` and rebuild the frontend. The catalogue, snapshot schema and recording identities are unchanged.

## Windows verification

**0.4.8 source check at `37dce90`.** Both version tests passed. The full `python dev.py check` passed 286 Python and 94 frontend tests and built the production frontend. Both Chrome exercises passed, including creating unnamed Runs in English and Simplified Chinese. Three real CPU recordings linked without supplied Run names reproduced the 9856 rows and 21 laps described below. The source check did not build a desktop installer.

**Earlier checkpoints.** The baseline at `f349167` passed 263 Python and 89 frontend tests. The domain stage passed 271 and 89, the track stage 277 and 89, the activity API stage 283 and 89, and the integrated workspace stage 283 and 93. The integration at `f796272` passed 284 and 94. After the cache change at `b274eaa`, 285 Python and 94 frontend tests passed. The remaining measurements describe these earlier comparisons.

* Run `python dev.py api` for [activity invariants](../tests/test_activity.py), [owner isolation and split clips](../tests/test_activity_api.py), [track revisions](../tests/test_track_library.py) and the existing analysis contracts. Checks include concurrent edits, transaction failure, missing media, stale bindings, damaged metadata, cancellation and restart. All 33 original OpenAPI paths and their existing definitions matched the baseline. Eleven paths were added.
* Run `python dev.py browser` for [the analysis desk](../frontend/tests/runDesk.mjs) and [the activity workflow](../frontend/tests/runActivities.mjs). Both passed in Chrome. Coverage includes four report sizes, 2412 telemetry values, language changes, two Sessions, separate Run views, ordering, quick import and a Session pinned to v1 after v2 was published.
* Private CPU checks used isolated copies of 0174 (2362 rows, 4 laps), the white car (4266 rows, 13 laps) and the Hong Kong pair (1614 rows and 2 laps per car). Each stage matched the baseline on the original path. Results and both exports matched byte for byte. A separate final Session with three Runs reproduced all 9856 rows and 21 laps. The linked path matched CSV bytes and overhead JPEG bytes. Raw tracking and JSON comparisons allowed only the new view identity and image URL where applicable.
* The private browser run exercised manual selection, automatic detection, queued cancellation, snapshots and recovery from invalid input. Both unit systems matched the baseline across six channels. All 21 report captures were compared with the fresh baseline. The largest changed pixel fraction was 0.000617 percent. Both runs logged eight calibration requests and three Windows connection resets during previews. Servers stopped. A previous Windows ZIP opened with media absent and retained its original bytes.
* Original route tracking times in seconds were 28.78, 23.99 and 30.08 at baseline, then 32.10, 24.01 and 30.31 in the final run. Chrome heap ended at 8.05 MB and 8.02 MB respectively for the baseline and final report checks. These samples cannot establish a throughput change or exclude slow leaks.
* In a separate timed trial the linked workflow rebuilt the same projection unnecessarily. With an existing compatible alignment, the three times fell from 43.52, 38.79 and 38.60 seconds at `f796272` to 28.09, 25.28 and 30.26 seconds at `b274eaa`. This interval includes job submission, tracking, reading results, both exports, image verification and a repeat read. It excludes linking. Other checks overlapped parts of the trial. A new recording or a different projection key still requires alignment.

Private recordings and local capture scripts stay outside Git. The public fixtures use generated inputs. Remote CI, CUDA, native packaging, macOS, prolonged load, forced power loss and physical map accuracy were outside this verification.
