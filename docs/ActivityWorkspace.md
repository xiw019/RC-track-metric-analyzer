# Activity workspace

This guide covers the 0.4.8 source workspace. See [architecture](Architecture.md) for the system diagram and contracts, the [checklist](ProjectChecklist.md) for ownership and the [Session plan](SessionPlan.md) for future work. The installed Windows build is unchanged.

## A Thursday at A Track

1. Choose **Sessions and runs** on the welcome screen or from the recording menu. Create **Thursday Practice** with the local date and venue. Leave Event and map empty. If several Sessions belong to a race meeting, give them the same Event.
2. Choose **New run** once per outing. Leave the name blank for **Run 1**, **Run 2** and so on, or enter a name such as Warmup. Each Session numbers new Runs by their position and skips names already in use. Reordering leaves saved names intact.
3. Choose **Link video**. Upload a clip or select a recording in the library. Both frame bounds are inclusive. A continuous video can supply several Runs. Add another link to the same Run for a second camera.
4. Choose **Open run** beside the desired source. Use the existing editor, tracking and analysis tools. Reopen the activity to switch sources. The original quick import still works independently.
5. Set Track Limits in a calibrated view. Open **Track library**, create a Track and Layout, select the reference video or Run and choose **Publish revision**. Edit the Session to select that revision. Publishing another revision leaves the original selection intact.

Create and save actions persist metadata. An unsubmitted form is a draft. **Save session** on a report still creates a separate analysis snapshot. Nothing groups old recordings by date or filename.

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
* [The workspace service](../src/web/services/activity_workspace.py) seeds each link with a copy of available calibration, floor, timing and lens settings. It copies existing tracks only if the entire tracked range fits. In that case it also tries to copy the projection cache into the private view. [The projection reader](../src/core/bird.py) checks its key before reuse. A missing cache can be rebuilt. [The recording store](../src/web/services/recording_store.py) resolves a view to the original media. Tracking uses source frame indices and writes to the view. Two links share video bytes and have separate mutable results.
* [Measured Session](../src/domain/race.py) and [recorded analysis](../src/analysis/recorded.py) still serve the analysis boundary. Participant observations live in result files. The catalogue does not maintain another lap total. [ZIP snapshots](../src/web/saved_sessions.py) remain on `/api/sessions`. The new workspace uses `/api/activities` and `/api/events`.
* [Track storage](../src/web/services/track_library.py) assigns successive revision numbers within each Layout. The [publication API](../src/web/routes/track_library.py) accepts a metric outline with optional holes and tile spacing or a calibrated recording with Track Limits. The latter records the calibration digest and source stamp. [The UI](../frontend/src/activity/TrackLibrary.tsx) publishes from a recording and previews saved outlines. A Session pins one revision from its own library.

A pinned outline identifies the intended layout. It supplies no camera transform, synchronization or shared distance axis. Until [registration](DigitalTrack.md) is verified, inspect each source independently.

## Storage and recovery

Each owner has a directory under `users`. It contains `activities.sqlite3` for Events, Session documents and recording views, plus `tracks.sqlite3` for the Track library. These catalogues use the Python standard library. An original recording retains its original files. Each link owns `studio/{link_id}` under the same owner. Reprocessing uses the existing queue and publication guard.

Recording availability uses the filename, byte count and modification time. A replacement preserving all three fields may evade detection. Treat a missing source as unavailable for playback. Open a saved ZIP to review its stored analysis. A broken catalogue must never trigger a library reset.

Stop the application and wait for workers to exit before copying the entire data directory, including both databases, any journal files, media, studio folders and snapshots. Test restoration on a separate copy. Do not restore one catalogue independently of the other. SQL rollback protects the catalogue. A process killed before link publication may leave an unreferenced folder. Preserve it for inspection.

To roll back this workspace, run the baseline `f349167` against a copy of the original library. It understands original recordings and snapshots. It cannot resolve linked video identities for playback. Keep the complete newer library so the activity branch can reopen it later.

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
