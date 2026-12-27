# RC Track Studio architecture

**Desktop baseline 0.6.2** · [Workspace walkthrough](ActivityWorkspace.md) · [Project checklist](ProjectChecklist.md) · [Engineering handoff](../HANDOFF.md)

Start with one Thursday practice at A Track. The driver takes three outings, moves a camera and wants to revisit the first outing. The visit owns three Runs. A recording supplies observations, a published map identifies a layout, and each Run owns its latest results. Each has its own identity and lifetime.

## System rebuild from 94622bc

The review found one root cause on each side. On the server, recorded evidence lives in mutable files beside the database. That produces inode and digest versions, a staging directory, receipts, repeated verification, three locks and a pending publication state. On the client, a recorded Run has three analysis implementations over one result and Live has a fourth. The target keeps one owner for each fact.

| Concept | Target owner | Retires |
| --- | --- | --- |
| Analysis | One row per tracking publication or Live capture. Recorded samples are written once to an immutable file named by that row. | In-place `tracks.json`, `previous.json`, the pending directory, file stamps and receipts that bind a generation to a Run. |
| Lap | One `lap` table. Live writes on a crossing. The analyser writes at publication or when setup changes. | Laps derived on read, the checksum index, the report cache and the ready, pending and review states. |
| Setup | One row per source with an integer revision. | Four JSON files hashed into a version and the owner headers that echo it. |
| Observation | A recorded track and a Live Stint share one record that references a vehicle ID. | Session numbers used as keys, alias files and the rename route. |
| Assignment | One log, one undo rule and one overlap check in seconds on the analysis clock. | Parallel Stint and recording logs and their two editors. |
| Run result | One row shape and one trace read for both clocks. | The `RunSource` union, two row adapters and eight lap shapes on the client. |
| Analysis surface | The desk for full telemetry and the workbench for timing-only Runs. Setup keeps a frame canvas. | The legacy review, its charts, tabs and instruments. |
| Client reads | One `useResource` hook and module stores for shared saved facts. One route reducer in Studio. | Six hand-rolled loaders, the threaded library cache and parallel navigation owners. |

Live and recorded input then differ in who writes analysis, observation and lap rows, in the clock and in the capture lifecycle. Keep positions at frame rate in a side table and keep the writer queue. Keep the tracker stack, calibration mathematics and the camera lifecycle. Follow the [delivery register](ProjectChecklist.md#system-rebuild-from-94622bc).

**Recorded evidence after R56.** The catalogue owns every recorded fact that can change. `setup` holds the calibration, timing line and lens of one source with an integer revision. Each write compares and bumps that revision in one transaction, so two editors at the same revision produce exactly one conflict. `analysis` holds one row per source for its current tracking publication. The worker writes the samples once to `studio/{link}/tracks-{analysis}.json`, measures the laps, then replaces the row, its `analysis_track` rows and its `lap` rows in one transaction. That insert is the commit. A failed, cancelled or killed rerun leaves the previous row and file. A samples file without a row is removed at the next start. `analysis.laps_setup` names the setup revision the laps were measured with. A result is ready when it equals the current revision. A setup write measures the laps again when the saved geometry still applies. Laps stay pending only for a calibrated source whose new geometry needs the video. The next report read with the recording aligns the frames and stores them. Standings, Run results, lap lists and vehicle assignment read these rows and never open a samples file. `X-RC-Setup` carries the revision and `X-RC-Tracks` the analysis id, followed by a rename counter after a display rename. The client treats both as opaque. The floor grid document had no writer and is gone. Live `passages` stay separate until the lap tables merge. Map `lap.analysis` and `lap.track` to a Stint, and `lap.at`, `lap.duration` and `lap.number` to the passage columns of the same names. A passage started at `at - duration` and is never estimated, because the Live clock does not time across a gap.

**Run metrics after R64.** [metrics.py](../src/analysis/metrics.py) computes every value a driver reads and [timing.py](../src/analysis/timing.py) holds the only lap clock. A Live capture feeds the clock one observation per frame. A recording folds its samples through it at publication. The two inputs differ in one explicit `Policy`. `LIVE` times one locked direction once per circuit. `recorded(fps)` pairs consecutive crossings in the same direction and joins a short gap with one estimated crossing. Both share one rule for a lost car: a loss of more than `LOST`, 0.4 s, ends the lap in progress, because the car can have passed the line unseen. The rule reads only the gap. It never compares a lap with other laps, so a slow lap stays a lap. A recording keeps the span between the crossings around such a loss as a lap with no time. It counts in no summary, has no sectors and the desk does not compare it. Live shows no lap for that span. Speed uses one `Chord` helper for both inputs, over at most four steps of one continuous run of positions.

`metrics.car_summary` is the stored record of one car in one Run. Recorded publication and each setup change write it to `analysis_track.summary` together with the `lap` rows, their `missed` frames and `sectors`, and `analysis.length`. The Live writer stores it in `stints.summary` in the transaction of each passage and when the car leaves. A passage maps to a lap as `started = at - duration` and `estimated = false`. `metrics.Motion` adds one floor position of a Live car at a time. It gives the speed on the live board and the peak speed, average speed and distance of the stored record, so a long Stint is never read again. A new finish line measures the laps again and keeps the stored motion. [live_measures.py](../src/web/services/live_measures.py) adds sectors, missed frames, G and `practice_runs.length`. With each passage it places the saved positions of the lap on even frames and calls the functions that measure a recording. While cars drive, a lap aligns with the reference lap of its camera view. At the end of the Run every lap aligns with the fastest one. Standings, the Run metrics read and the lap lists load these rows. 

`GET /api/activities/{session}/runs/{run}/metrics` returns the stored metrics of one Run in one shape for both inputs. It reads the adopted result. `?source=live` or `?source={link id}` names another result of the Run. It answers 404 when the Run has no such result, 409 when several recordings wait for a choice and 503 while a calibrated recording still needs its video to measure laps.

```
{ session_id, run_id,
  source: "live" | link id,
  open: bool,                 // a Live capture that is still being written
  calibrated: bool,           // a floor scale exists, so speed and distance can exist
  track_detected: bool,       // a driving boundary is saved with that floor scale
  finish: { placed: bool, default: bool },
  lap_length: number | null,  // metres, when laps align by distance
  cars: [{ id, label, review: bool, on_track: bool | null, vehicle_id, vehicle: number | null,
           laps, last, best, average, consistency, ideal,
           peak_speed, average_speed, distance, peak_g, observed }],
  vehicles: [{ vehicle_id, cars: [car id], laps, last, best, average, consistency, ideal,
               peak_speed, average_speed, distance, peak_g, observed }],
  laps: [{ id, car, number, duration: number | null, start, estimated: bool, missed: number | null,
           sectors: [s1, s2, s3] | null }] }
```

* `cars[].id` is the Stint id for a Live capture and `{link}/{analysis}/{track}` for a recording. `laps[].car` repeats it and `laps[].id` is `{car}/{number}`. `vehicle_id` is the library vehicle, or the car id while a recorded track is unassigned. `on_track` is null for a recording.
* A vehicle can own several cars of a Run, as Stints or as recorded tracks. `vehicles` gives one summary over all of them. Lap values join the stored laps in row order by the same rule. `peak_speed` and `peak_g` take the maximum, `distance` the sum, and `ideal` the best sectors of tracks in one recording. `average_speed` and `observed` are null for a vehicle with several cars, because the shares have no common clock. Session standings carry the list for the whole Session as `vehicles` and for each Run as `run_vehicles`. The vehicle library returns it beside its Stints.
* Times are seconds on the clock of the input. `laps` is a count, `last`, `best`, `average` and `ideal` are seconds, `consistency` is a percentage, `peak_speed` and `average_speed` are km/h, `distance` is metres, `peak_g` is g and `observed` is a share from 0 to 1.
* `average` is the clean average. It leaves out laps slower than 1.07 times the median lap. `consistency` needs three clean laps. `peak_speed` and `peak_g` must hold for 0.1 s. The report carries the same record as `car.summary`, so the catalogue, the analysis JSON and the desk agree. The per-frame `speed` and `g_total` samples, and the CSV rows made from them, are single readings and can exceed the held peak, most often next to a gap. `ideal` adds the best three sectors.
* A value is null when it cannot be measured. Lap values are null without laps. `ideal`, `sectors` and `lap_length` need distance alignment, which needs a floor scale. Motion values need a floor scale. A Live frame is observed when saved positions at most 0.2 s apart surround it. The distance of a Live car starts at its admission. `duration` is null for a span of a recording in which the car was lost for more than 0.4 s. `lap.duration` is NULL for it, and Session standings leave the span out.
* A lap read returns `aligned`, or null without a floor scale. It has 201 readings of time, speed, acceleration and G at equal distances along the fastest lap of the Live view or recorded analysis, with the corners of that lap. `metrics.aligned_lap` makes it for both inputs. `image` is the URL of the overhead picture under the path. For a recording, `overhead.json` keeps the geometry of the cached picture in the recording folder. It is a cache like the picture. When it does not match the saved floor geometry, the lap returns camera pixels and no picture. `track_maps` keeps one overhead picture of each recognized view with its tile grid, and the client draws the circuit and the racing lines from them without a video.
* The reading of a car at one instant uses the names `car, lap, elapsed, speed, accel, g_long, g_lat, g_total, observed`. For an open Live capture `GET /api/live` carries it as `now`, one row per car on the board, where `car` is the Stint id. For recorded playback the client looks the same channel names up in the samples of the report at the playhead.

**Limits and results.** Tracking ignores positions outside the track limits, including everything above the horizon of the floor. A frame that could not be aligned is not filtered. [Find cars](../src/core/rf_recovery/search.py) accepts a score of .90 inside the limits and asks for .95 when a recording has none. A changed outline does not change saved tracks. The tracks file keeps the outline of its tracking as `limits`, and the report carries the current one in `calibration.drive_mask`. While the two differ the client says that the results use the previous limits and offers **Track again** on the report, the track setup and the Cars step. A gap scan or a correction keeps the older outline, because it keeps older positions.

**Default finish line after R65.** When the setup of a recording has no finish line, `analyse` asks [default_finish](../src/analysis/timing.py) for one and times the laps from it. The function reads the measured path of the car with the most positions, in floor metres when a plane measured the laps and in camera pixels otherwise. Let D be the diagonal of the bounding box of that path. Each continuous run is resampled every D/256. The bend at a point is the angle between the chord that arrives over the previous 0.1 D and the chord that leaves over the next 0.1 D. A straight is a maximal run of points with a bend of at most 12 degrees. The longest straight wins, then the lower mean bend, then the earlier one. The entry lies 0.1 D after the first point of that straight in the driving direction. The line passes through the entry at a right angle to the chord over the next 0.1 D. On each side it reaches 1.5 car sizes beyond the outermost pass of the car through that straight, and at most halfway to any other pass, so a neighbouring lane cannot cross it. No line is chosen when the path moves less than six car sizes or has no continuous run of 0.2 D.

The chosen line is derived data, like the laps. The report names it in `finish: { placed, default, line, frame, world }`, where `line` is in camera pixels on `frame` and `world` in floor metres. `bird.finish` stays the line of the driver, because the finish editor starts from it. The metrics panel tells the driver that the laps use a default line and opens the finish editor. The overhead map draws the line from `world`. The laps transaction stores the same object in `analysis.finish`, and the Run metrics answer `finish.default = true`. The setup stays as the driver left it and its revision does not move. When the driver saves a line, the existing setup-change path measures the laps again from that line and clears `analysis.finish`. Clearing the line brings the default back.

**Live default line after R65.** `Continuous.arm` needs a track area. The line is optional. Without one, cars are admitted and their positions stored as usual, clocks time nothing and `finish.placed` is false. Every 0.5 s [start_line](../src/live/practice.py) asks the same `default_finish` for a line from the path of each timed car since its admission or its last gap above 0.4 s. The path is long enough when two conditions hold. It contains the start of the chosen straight, and the Live clock times one complete lap of that path across the line. The car has then shown the whole circuit. The first car that qualifies fixes the line for the Run in this view. A recognized track chooses on the floor, like a recording. The Live line extends 3 car sizes past the known passes instead of 1.5, still at most halfway to any other pass, because later passes are unknown.

`PracticeStore.retime` then folds the saved positions of every Stint of the Run in this view through the clock, in one transaction, so laps driven before the choice count. The same call runs when the driver draws a line while the system is choosing or after it chose: the driver's line replaces the default and measures the earlier laps again. A drawn line stays locked until the Run ends. The geometry of each Stint stores the line and `default`, and the Run metrics answer `finish.default` from it. `GET /api/live` reports `finish_default`, and an empty `finish` while `tracking` means that a line is being chosen. A frame gap keeps the line. A reconnected camera keeps it when the recognized view matches, through the check that reuses a saved finish. An unrecognized view cannot be compared, so the Run chooses again. A default is never saved for later Runs.

Live and recorded input can still differ. A recording sees every lap and takes its longest straight. Live fixes the line from the first circuit. On one repeated path both choose the same entry. When two straights are about equal, or the driver changes the path, they can choose different entries. Each lap still covers one circuit, and only the split between neighbouring laps moves. A car that never closes a circuit without a gap gets no line and no laps.

Session standings return the same rows as `entries`, each with its stored `summary` and its laps nested. The report keeps `chrono` for the distance traces, corners and best sectors of the desk.

[TrackMetrics](../frontend/src/analysis/TrackMetrics.tsx) shows these values for every source with the same columns, on the desk and in [RunWorkbench](../frontend/src/analysis/workbench/RunWorkbench.tsx). It formats and never averages. The client computes one number, the gap to the reference lap. A null value shows a dash. For a recording the metrics read and each lap trace accept `X-RC-Tracks` and `X-RC-Setup`. The metrics response names the current pair, and a stale pair answers 409. A recorded trace at `/sources/{link}/laps/{track}/{number}` and a Live trace at `/api/practice/{session}/runs/{run}/laps/{stint}/{number}` share `points: [[seconds, km/h | null, x, y, starts after a gap]]` with `view`, `width` and `height`.

## Vehicle assignment and analysis reports

* A car is a Live Stint or one track of one recording analysis. Its ID is the `cars[].id` of the Run metrics. [assignments.py](../src/web/services/assignments.py) keeps one log for both in the table `assignments`. The highest revision of a car is current. Undo appends a copy of the decision that `undo_to` names, so repeated undo walks back one decision at a time and survives a reload. The overlap check runs once per Run after a whole batch, so two cars can swap vehicles. `Input` in that module states the only differences between the sources: a recorded track can have no vehicle, and Live assignment is locked while the camera is on. A recorded batch also names the analysis version that the driver saw.
* GET, POST and PATCH `/api/activities/{key}/vehicles` read the directory, name a vehicle and save a batch. `?source=` is `live` or a Run source link. The [client module](../frontend/src/vehicles) has one reader and writer, useVehicles, and one AssignmentForm for the Run workbench, the lap dialog and the Stint history. A selection pins the revisions seen at selection time. A refresh supplies current labels without silently accepting a peer edit.
* A tracking result supplies explicit car IDs and inclusive frame bounds. A row position cannot identify a vehicle. A sparse car sample cannot determine a clip boundary. Rebuild results that lack this metadata. Run source links hold synchronization inputs. Playback applies the clock offset.
* AnalysisDesk creates a report for one recording generation. ReportView renders controls through a React portal. The report owns lap order, selection and playback commands. Each render indexes selected laps by the report's lap objects. The renderer owns the two video elements, animation and chart layers. It paints frame readouts without rebuilding the controls. A change of car or ordered selection invalidates the corresponding map. Style and language changes keep the players alive. Closing or replacing a report releases the players and resize listener.

## Workspace ownership

* The tracking worker pins session_id, run_id and video_id at admission. The last value is the Run source link. Startup loads the Session index and active jobs independently. A job can request a single missing Session detail. An unavailable or mismatched link cannot open the editor. When a peer removed the pending owner, a 404 drops its stale row. Other failures leave Reload available. A camera takeover aborts the pending reads. The Session index no longer interprets job lists. Interrupted work still uses the owner-checked last-job receipt and never starts a second job.
* ActivityWorkspace owns one upload at a time, including file count checks, progress, publish and failure cleanup. An import creates a Run and opens the new source. The link form keeps uploads separate from the fetched library until the driver confirms a clip. A retry keeps the selected upload. The target Session supplies the revision for every write. Catalogue, recording and camera commands pass objects to apiResponse for JSON serialization. Lens uploads keep their FormData boundary.
* The editor supplies saved calibration and report data to its tools. The report refresh hook owns publication and conflict checks. Only a ready grid can display the review or edit dialog. A new scan or manual override clears the dialog with its proposal.

* The Session catalogue owns list writes. New or saved Sessions move to the front. Loading details or removing a Run preserves rail order. ActivityWorkspace selects one form or trash panel. The Run list and the fresh Session check use the same target rule. A clock or adopted choice opens results. A single recording opens directly when available and can fall back to its saved report offline. Multiple unmeasured sources require an explicit choice. A source chosen explicitly stays pinned.
* Studio, LiveCamera and Workspace use separate instances of the same foreground command guard. This prevents duplicate submissions within one render and keeps camera recovery independent of a pending editor read. Studio still owns writes from Run review. A blocked dialog save must keep its draft. Cancel is disabled during a pending projection and returns when the request settles.
* The recording editor uses Car, the manual selection limit and the first available number. A manual Live capture only previews and records. Only automatic timing draws track marks and chooses cars. A recording can retain an explicit report link during correction. Matching numbers alone never restore that link.
* The recording draft owns its range, focused box, selection and correction flag. Detection, tracking, change detection and navigation consume the same analysis inputs. A saved report restores the range and boxes together. Only navigation captures a restorable snapshot. The active editor dialog owns the name, inspection or projection being edited. Calibration converts the finish line to floor coordinates at save time.

## Read boundaries after retirement

* The Studio package includes only the matching solver from `src/core/mot.py`. The fixed-camera experiment owns its tracker. The constant-velocity comparison filter belongs to its regression test.
* The vehicle directory owns the name and visibility of a car across Live and recordings. A training label is a column of the assignment that confirmed it. Without its photo it has no effect.
* Read Stint history from `GET /api/activities/{key}/vehicles` and recent passages from `/laps` under the same Session. Neither read constructs a capture writer. Standings read the adopted clock without loading raw track records. The [photo contract](IdentityStorage.md#photo-provenance) is owner-local.
* Studio has no accounts and one library. `RecordingStore` holds its folder and catalogue. The API accepts only same-origin requests from this computer. The application factory owns HTTP assembly. Import measurements, schema types and frame readers directly from their owners.
* Grid and tile editors share the reference frame viewport. Replay draws from ordered samples and preserves correction gaps. Comparison requests retain only selected laps and use the same snapshot retry behavior as Run review.

## How to decide what to keep

Design each module from the driver's task and the records that must survive it. Use the previous app to find useful behavior and compare outcomes. Its screens, file formats, database schema and API paths can change. Keep a component when its inputs and outputs still fit the new ownership rules. Replace it when it needs to infer a Run from a file, a screen or the most recent request.

For example, a driver can time a Run without recording it, link one clip to two Runs, or review saved laps after disconnecting the camera drive. Test those cases alongside normal import and replay. Compare lap times, selected cars, replay positions and recovery after interruption. Preserve intentional behavior and document any old result that was wrong.

## System review from 84b3b26

Follow an outing across the following boundaries. Entries in the last column are projections, temporary controls or invalidation rules. They do not create additional owners. The [delivery register](ProjectChecklist.md#system-review-from-84b3b26) identifies the replacement work and its tests.

| Concept | Who creates or changes durable evidence | Consumers and lifetime |
| --- | --- | --- |
| Event | Organizer edits optional grouping in catalogue events | Sessions reference the event. Changing a label does not rewrite Runs. |
| Track | Owner saves a venue through TrackLibrary | Session and map selection reuse it. A typed visit label does not create a track. |
| Track Layout | Owner groups a course under a track | The library and recognition compare courses. Candidate selection stays in the editor. |
| Track Revision | Publishing stores a specific map in the track library | Session pins and matching refer to that revision. Publishing again preserves earlier geometry. |
| Session | User creates a dated visit through ActivityWorkspace. The catalogue checks the version on save. | SessionView reads ordered Runs. Standings uses visible results. Trash masks the visit. |
| Run | User adds or imports an outing, or Live admits one in the same transaction as its journal | RunList, review and timing keep the same parent through renames, reorder and Trash. |
| Recording | Attach or clip creation writes a source link and pinned view under one Run | Editing, playback and jobs use link ID and inclusive frames. Another Run can link the same asset independently. |
| Media Asset | Import or capture publishes a file in the owner video directory | The library discovers files. Missing or replaced bytes block media access without destroying saved laps. |
| Camera Source | The device probe or phone receiver provides a transient input | Capture owns the stream. A selected device is UI state. Confirmed finish presets have their own device and view scope. |
| Live Capture | The receiver starts, admits cars, flushes evidence and closes or recovers a journal | Polling consumes progress. Track loss or interruption ends acquisition. Optional clips can survive it. |
| Calibration | Editor saves checked marks and limits for one link. Live confirms a camera finish separately. | Draft marks can be cancelled. A changed setup invalidates measured projections and requires review of a pinned result. |
| Tracking Result | TrackingJobs verifies the binding before publishing samples for one generation | Analysis, export and replay read original tracks. Replacing tracks invalidates old measurement and assignment keys. |
| Timing Result | Live commits passages. ResultService projects recorded tracks and setup. The Run records explicit adoption. | Run review and standings share the selection rule. A broken or stale choice stays pending. Rebuild derived facts only from verified evidence. |
| Vehicle | Vehicle directory creates a library ID and records its optional name and photo scope | Vehicle Library edits the car. Each Session reserves its own number. Trash filters contributing evidence. |
| Vehicle Identity | A user confirms a Stint correction or a generation-specific track assignment with a revision | Current assignments feed display and standings. Undo preserves history. Detection IDs and display aliases never identify a library car on their own. |
| Driver | No independent driver record is required by the current workflows | A label on a car or trace does not assert driver ownership. No identity join uses a person's name. |
| Lap | Live records a crossing or analysis derives an interval in one measured clock | Timing, comparison and CSV use original boundaries. Changing a name or number leaves lap keys intact. |
| Stint | PracticeStore opens and closes a continuous visit by one car and journals samples and passages | A correction can change attribution without moving the clock. Recording-only cars do not need a synthetic Stint. |
| Telemetry | Capture commits positions or the analyser derives channels from measured samples | The desk charts and maps project requested data. Screen coordinates, cursor and comparison selections expire with the view. |
| Analysis | ResultService validates a report. RecordedAnalysis exposes a read-only view. | The desk and RunWorkbench consume report or journal data. Filters and comparison choices are local. No second Session object. |
| Replay | Player opens a selected observation clock and owns playback callbacks | Seek, rate and lap range are transient. Switching camera alone never adopts timing. Dispose resources on exit. |
| Export | The export route verifies editor selection and versions. Direct download reads current evidence. | JSON, trajectory CSV and offline review are independent copies. They never write back to the catalogue. |

### Module decisions

| Decision | Boundary and rationale | Remaining constraint |
| --- | --- | --- |
| REWRITE | Catalogue initialization replaces per-writer DDL and optional schema branches. Practice Store, vehicle directory and recording assignments share it. | Reinitialize experimental data. Do not mix schema snapshots. |
| MERGE | Store vehicle name and photo scope together. Queue a Live crop with its timestamp and camera. Share current assignment selection and adopted timing. | Preserve independent source clocks, user corrections and recording-only admission. |
| REFACTOR | Result Service validates compact evidence. Activity Catalogue batches ordered standings inputs. Recording Store validates IDs before projection. | Still stat selected files. Keep expensive measurement outside writer transactions. |
| SIMPLIFY | Studio owns navigation and one operation per load or save. ActivityWorkspace owns Session selection and import. SessionView and RunList render current data. | Workspace still coordinates editor drafts, job recovery and publication. Split a write only when its failure and retry can be tested independently. |
| MERGE | Track Library, CameraAlignment and TrackMatch share cancellation and stale read handling. The API supplies compact source options. | Keep separate map decisions, writes, error recovery and calibration drafts. |
| KEEP | Recording Library manages files. Camera Session and Live own stream and shutdown. Tracking Jobs owns cancellation and receipts. | A media asset cannot authorize a Run edit. Test camera hardware separately. |
| KEEP | Car Selection, calibration geometry, Analysis Desk, Run Workbench, the setup RacePlayer, telemetry and charts use different interaction or clock boundaries. | Share measured evidence and display settings. Avoid making the analysis clock control capture. |
| SIMPLIFY | Localization and settings stay in the existing providers. Retry controls reuse localized actions and focus behavior. | Language changes must preserve unsaved work. |
| DELETE | Remove snapshot Session aliases, duplicate review flags, optional vehicle tables, unused auth and CSS paths and the editor import cycle. | Keep the full activities API for the export tool. No compatibility reader for retired tables. |

### Editor and replay lifetimes

1. Studio selects a Session, Run and source. The editor opens with one GET to /api/videos/{id}/editor and all three owner headers. The server verifies the link and stamps metadata with the setup version. For tracked sources the report read must match that setup. A peer setup write invalidates this read. Reuse the serialized result bytes. An untracked source returns a null result and the explicit tracks version "none".
2. The client checks both source IDs, ownership headers and version presence. Only a setup conflict during open can restart once. Metadata remains available to the library and boundary check. Report refresh and export remain pinned. Never repeat a write after an ambiguous response.
3. Workspace owns the current draft over the saved setup. Studio only records a draft on return or source change, keyed by the selection. A failed switch keeps the current editor mounted. The scan belongs to its setup. A pending dialog rejects reentry even before React renders. Failure permits a retry with the same draft.
4. A mounted workbench indexes rows, best laps and car order from measured laps with a distance trace. A car or lap without one stays in the timing tables and on the map, and only its own comparison is unavailable. The server finds the braking zones of a lap in `metrics.align_laps`, and the client pairs the zones of two laps that overlap. Keep the first equal time. Build chronological and time-sorted views separately so comparison never changes replay order. The second comparison slot supplies the reference. Prefer the measured sustained peak in workbench labels, falling back to raw peak speed when unavailable.
5. Live and recorded playback share preview state and the clock. Only recorded playback falls back to stills. A still has one outcome for its frame. The monitor and player share an interval summary keyed by immutable samples. Clipped slices and replacement reports own distinct keys. Offline media URLs live for the review. Temporary CSV, JSON and PNG downloads use a separate revocation timer.

### Shared vehicle directory and report recovery

The driver reviews a particular version of each selection. A refresh may preserve a draft but cannot advance its write preconditions. On a conflicting rename, offer the proposed name for review against the current photo scope and shell. Recording panels and lap dialogs each own their selected Track revisions. Live checks correction counts again after a write before offering undo. Only the server commits the batch.

Saved reports, recording cameras, Live lap clips, paged Session laps and standings, the verified grid fit, the hardware probe, the photo limit and the activity library reads use useResource. The host key scopes data to its owner. A page or roster change cancels the previous read. Keep the last page navigable after failure, but hide failed standings until a fresh response arrives. Retrying a player drops the old media first. The playback clock detaches the media URL and resets the element when its ref is released, even during a pending load.

Run result reads and adoption responses include the ordered camera links from the same RunInputs snapshot as the clock candidates. RunRecording.camera owns the stable public link fields. Both the timing picker and replay picker use those names and positions. File availability and tracking flags belong to Session discovery. Replay checks media when the driver selects a camera so disconnecting a disk leaves saved timing unchanged. Retry reads that camera again.

In a writable Session the Open run action rechecks a previously single-source Run against current Session detail. A newly adopted clock or a second tracked source can change the destination. Explicit recording actions keep their selected link. Preserve the read-only fallback when catalogue recovery fails.

A library name can equal a generated Session number. In an assignment selector, append the localized library marker to the named option only while its literal name matches a displayed anonymous number. Neither stored names nor assignment IDs change.

Recording playback owns the focused car and selected lap. Ordinary laps and fastest laps in Car records use the same showLap action as the comparison table. Online and offline hosts pass the playback object. Only the online host can offer finish-line editing.

The playback clock owns readiness per media URL, video failure and the end of a playback interval. RacePlayer waits for decoded data before dismissing the still frame. LapPlayer can seek on metadata and offers a successor only for a complete multipart lap. The last frame and native ended event enter the same handler. Finish a part once, then either advance directly or stop at the final frame. Ignore interrupted play promises and notifications from detached elements.

The Session catalogue and Run results read Live presence and explicit choices from the same visible Run joins. A has_choice flag survives missing recording analyses. It is a navigation hint, never an adopted source. Opening a saved timing Run reads the current result index even when the list showed only Live. A peer may have adopted a recording. Suppress the selector for a lone adopted Live clock. If the chosen measurement disappeared, previewing another source must leave the Run out of totals until explicit adoption. Active capture still reads its journal directly.

Catalogue browsing and camera recovery both validate Session identity and the presence of Run details in readSession. The recovery view owns the timeout and rechecks camera ownership before using the result.

VehicleLibrary needs only the owner workspace and Session ID. It owns the edit transaction and Stint revision check. PracticeStore manages capture. Both use practice_identity.history inside the caller's snapshot and resolve clips through ActivityWorkspace. Standings chooses each Run's clock before reading Stints. An empty Live selection still checks Session visibility.

A VehicleDirectory lives for one SQLite transaction. It reads names and photo sharing together and loads Session numbers on first use. Recompute visibility from current assignments after a write. A Live split issues one number per batch and indexes it by the new vehicle ID. The same directory can read that car before commit.

Creating a named car from the directory or a recorded Track defaults to Session-local photos. The name remains selectable across Sessions. A name-only update preserves the stored scope, including the initial flag on an anonymous Live entry. Its photos are ineligible elsewhere while unnamed. The editor explicitly sends the displayed scope when naming it, initially off. API clients should also send that choice and the previous displayed value when naming an anonymous car.

Recorded video owns pointer capture, coordinate conversion, cancellation and rectangle construction in useBoxDrag and dragBox. Live marks are single clicks on the picture. Recording selection clamps to pixels, checks the current frame and rounds at commit. The time field consumes Escape only while it has a draft. The player owns the next Escape and Workspace owns the decision to leave manual selection.

The number formatter in [format.ts](../frontend/src/format.ts) owns display precision and the missing-time marker. Keep the fractional gate offset in chart timing, zero at playback start and the original frame assignment in trajectory exports. Formatting must not round stored measurements.

Keep generated Session numbers numeric until display. Preserve user names and recording aliases verbatim. Run review resolves the current label from the selected lap ID while trace reads stay pinned to the original observation. Session totals group by vehicle ID across Runs. Only confirmed assignments merge recording fragments.

A saved car has an ID, a library name and a number issued separately in each Session. Live and recording editors share [identifier and name validation](../src/web/schemas.py), [creation, numbering and directory projection](../src/web/services/vehicle_directory.py) and [option labels](../frontend/src/vehicles/VehicleOptions.tsx). Both show named vehicles first, then visible anonymous numbers. A reserved number alone does not prove visibility. Live can reuse the Stints already read in its transaction. A recording-only Session needs no camera to manage the directory.

A recording alias remains a label for one tracked object. Creating a library vehicle from a recording assigns the selected tracks in the same transaction. Clearing a recording assignment removes the link. Splitting Live Stints can instead issue one new number for the selection. Keep the two overlap checks on their original clocks and preserve the distinct undo histories. Photo sharing and shell changes stay explicit library operations.

The editor owns a single report issue. The job poller hands over a checked receipt. Retain it on transient failure so Refresh retries a read against the completed generation, even for a first analysis. A calibration refresh checks the previously displayed generation. A successful read or terminal conflict clears only the matching job bookmark. Cancellation preserves the prior report and any unresolved calibration issue.

## Reorganization review

The review at `85ef227` recommends replacing the coordination around an outing while keeping its measurement engines. The [failure cases](ReviewVerification.md#reorganization-review-at-85ef227) drive the [implementation order](ProjectChecklist.md#application-reorganization). The following table summarizes the ownership decisions.

| Owner | Keep | Replace |
| --- | --- | --- |
| Library | SQLite parent keys, visibility views, recoverable Trash and stable links | Any inference of car existence from a Live Stint. A Vehicle belongs to its library. A Session issues its local number. |
| Session | Visit, event, track revision, ordered Runs and the standings view | Standings that reconstruct readiness from the presence of files. Aggregate the same published result exposed by each Run. |
| Run | Original Live passages, source links, explicit version checks, independent observation clocks | Separate decisions about which result is ready. Publish a compact summary for one measured generation and record the choice against that generation. |
| Recording link | Media fingerprint, inclusive frame interval, calibration, raw samples and derived projection | Display names or assignment availability determining whether a lap is readable. Corrections retain their own revision and preserve raw lap keys. |
| Client | Playback, lap comparisons, charts, editing gestures, draft and job recovery | Independent page-level write flags and multiple primary routes. One Run coordinates outstanding writes and refreshes. Components own transient display state. |

### Run behavior

1. Resolve the selected source and its published measurement together. An explicit choice pins a generation. A new analysis requires review. A pending projection is visible on both screens with a retry path. Repair a missing summary from validated evidence and do not recompute an already cached report. A corrupt alias falls back to the observation label with a local warning.
2. Load a compact summary including confirmed vehicle references and stable lap keys. Load samples on demand for selected laps and open the full assignment directory only for editing. A failed identity read stays visible and recoverable. Preserve existing numbers, undo history, shell rules and photo sharing controls.
3. Use a single Open run action for timed, recorded and mixed Runs. Show media management separately. Switching camera changes playback only. Previewing timing changes the displayed measurement only. Explicit adoption changes the official result. If clocks are unrelated, continue independently and mark the view unsynchronized.
4. Keep selection and edits scoped to the Run and source generation. A correction starts at the selected lap and preselects its Stint or recorded fragment. Retain position on correction, undo, failed save and stale response. During a write, either hold navigation or complete it through a surviving Run owner that refreshes the correct Session. Read a projection against the setup revision before showing it.

### Implementation boundaries

* [ResultService](../src/web/services/result_service.py) measures the samples for one setup revision and stores the laps and summaries. Video decoding runs outside the writer transaction. [Run results](../src/web/services/run_results.py) determine the adopted generation and publication status for the Run and Session.
* The [vehicle directory](../src/web/services/vehicle_directory.py) resolves names and visible targets for both [Live Stints](../src/web/services/vehicle_library.py) and [assignments of either source](../src/web/services/assignments.py). A stale window cannot revive a hidden anonymous number by assigning another track to it. An audited undo can restore its own previous number.
* [Run writes](../frontend/src/analysis/workbench/runWrite.ts) coordinate navigation, adoption and corrections. [RunResults](../frontend/src/analysis/workbench/RunResults.tsx) cancels outstanding reads before adoption. [Replay](../frontend/src/analysis/workbench/RunReplay.tsx) uses the same source numbering as the timing picker and the editor, counting offline links. The media clock is independent of adoption.
* The [overhead projection](../frontend/src/analysis/workbench/session.ts) uses the floor coordinates of the image corner and the pixel scale supplied by the engine. The workbench and the finish editor share that transform. A manually placed grid can have a different origin. Keep its anchor for grid drawing. Playback does not need to fit a transform from observed cars.

Roll back code and the corresponding disposable library together. Preserve earlier libraries in place.

## Continuous timing on the development branch

See [Vehicle identity and streaming storage](IdentityStorage.md) for the current data model. The timing board uses a Session entry number. Each Stint may contain several observation tracks. Reconnecting a track preserves completed laps. Only the application service attaches observations to persistent identities.

[Continuous practice timing](ContinuousTiming.md) adds an optional desktop input to the same Session catalogue. A Run covers a period of track activity. Each vehicle has its own Stint and lap clock. Camera timestamps, observations and identity corrections stay with the Run even without video. The receiver owns capture independently of browser polling. The application commits measurements incrementally and publishes optional clips through the existing recording views. Manual recording and file imports keep their previous lifecycle.

## Session and Run ownership

The first catalogue write installs [the complete schema](../src/web/services/catalogue_schema.py) in one transaction in `run-library-v9.sqlite3`. Recording-first and Live-first visits use the same identity directory, timing tables and visible parent keys. A failed bootstrap can retry. Opening a library recovers interrupted capture separately. No previous experimental catalogue is read or migrated. Keep the original libraries and media for rollback. A schema change starts a new file name, and older files stay untouched and unread.

A Session save cannot drop a Run or detach a recording by omission. Only explicit Trash changes Run visibility. A stale version or incomplete tree rolls back the whole transaction. Hiding a Session also hides the original Run evidence from photo learning and standings. Restoration keeps independently hidden children hidden.

The domain already defines Sessions, Runs and links. The timing journal and the recording workbench already represent the same driving in different clocks. Keep those components and the existing user workflow. Replace the part that previously let a media index entry authorize a report independently of its Run.

| Responsibility | Authority | What can change independently |
| --- | --- | --- |
| Visit | `activities` | Name, date, notes, optional Event and track revision |
| Outing | `runs.session` | Name and display order without changing the Run ID |
| Camera or clip | `run_sources.run` | Each link selects one asset and optional inclusive bounds. Several links can use the same file. |
| Verified media | `run_sources` | The file stamp and resolved range at attachment remain pinned. |
| Live evidence | `practice_runs`, Stints and passages | A Run can have timing without any media. Trash hides its journal until restoration. |
| Recorded report | `analysis` row and `studio/{link_id}/tracks-{analysis}.json` | Each link owns its setup row, its current analysis and that immutable samples file. A file name cannot identify an outing. |

The [row writer](../src/web/services/activity_rows.py) preserves parent keys. The [catalogue](../src/web/services/activity_catalogue.py) reads a link and both parents in one indexed query. A rename does not rewrite its children. Live admission inserts a Run and its timing row in the same transaction. A timing page, identity lookup or lap replay checks that the Run still belongs to the Session that recorded it. Trash stores a marker against the original parent keys. The visible Session, Run and source views exclude those markers. Restoring a parent retains any earlier child markers.

The [tracking queue](../src/web/services/tracking_jobs.py) retains the recording selected at validation. Admission, worker startup and publication check the original binding. A Session rename or reorder keeps the binding valid. Changing the owning Run or the selected interval invalidates it. `video_id` in the Studio API continues to mean the link ID. The `find` route defaults to the selected clip's first and last frames and rejects an explicit range outside them.

See [ownership verification](ReviewVerification.md#relational-run-ownership) for failure cases and rollback.

### Independent revisions

The editor and export token combines the immutable published tracks with an optional alias revision. Track aliases live beside the corresponding measurement. A rename invalidates stale editing forms and preserves assignments, timing choices and lap keys. A fresh tracking publication has a different identity even for identical samples. A [vehicle assignment](../src/web/services/assignments.py) also requires a per-car edit revision and rejects simultaneous observations of one vehicle in one camera clock. Session numbers are issued through the [shared directory](../src/web/services/vehicle_directory.py).

[Run results](../src/web/services/run_results.py) keep an explicit choice against the measured generation and timing setup. Preparing a camera for adoption runs outside the catalogue transaction. The writer then rechecks the complete selection and binding. The raw Live journal is independent of that choice.

## Editing a Run source

The [editor source](../frontend/src/library/recording.ts) captures the Session, Run and link at open. All three IDs form the editor, draft and replay bookmark key. The replay selector and video player still use the link as their media address. A rename leaves the selection valid. Switching to another Run remounts the editor, even if the camera and clip bounds match.

Editor JSON calls under `/api/videos/{video_id}` send `X-RC-Session`, `X-RC-Run` and `X-RC-Source`. The [recording dependency](../src/web/routes/recordings.py) resolves the recording once and checks the entire selection when any of these headers is present. It returns the verified IDs in the response. The client checks them before accepting any data. This is a consistency check between windows. A partial selection fails. Unscoped API callers still resolve the current link. Media elements, downloads and job status URLs retain their existing addresses.

Calibration, boundary detection and report measurement keep the resolved recording through slow operations. Publication checks the binding again. Only requests for the same recording and calibration inputs share a pending automatic boundary check. The [tracking hook](../frontend/src/analysis/useTrackingJob.ts) owns submission, cancellation, polling and retrieval of the completed report. If the job already finished, **Refresh report** retries just the result read. It also works on a first analysis with no previous result.

### Editing the setup of a Run source

Each recording link owns its camera geometry, timing line and limits. Two Runs can use the same file and still have different setups. The [recording store](../src/web/services/recording_store.py) versions the link and its calibration, timing and lens together. A new link already has a version before the first mark. Track samples, names and rendered overhead views are outside that version.

Read `X-RC-Setup` with the video metadata. Send it when saving calibration, a camera or overhead finish line, track limits or a lens. The response pairs the saved value with its new version under the same lock. Linked writes with a stale or missing version return HTTP 409 and `X-RC-Conflict: setup`. Keep the dialog open so the driver can see the rejected change. Reopen the Run to review the latest setup.

[Saving a calibration](../src/web/services/calibration_edits.py) finds the track limits in the same request when the floor projection changes. An outline that the driver drew or cleared stays while the projection is the same. A new lens moves the projection, so its request finds the limits again and returns them. Detection runs outside the write lock, and the save conflicts if another edit moved the setup meanwhile. The [editor](../frontend/src/library/recording.ts) holds a version alongside its saved calibration. A draft returns only when that version and the report are unchanged. See [concurrent setup checks](ReviewVerification.md#concurrent-setup-edits).

### Opening a consistent editor

The editor sends the setup version from metadata on `GET /api/videos/{id}/results` and checks the returned `X-RC-Setup` before showing measurements. The [report route](../src/web/routes/results.py) rejects a mismatch before reading tracks and checks both saved inputs again after it renders the response. Saved reports resolve their own inputs without a video path.

[Opening a Run](../frontend/src/library/recording.ts) retries the metadata and report together once when the setup changes between requests. A later conflict in an active editor asks the driver to reopen. A transient failure offers a read-only retry with the version returned by the successful save. [Report state](../frontend/src/calibration/useReportRefresh.ts) publishes the setup and measurements together. [Job polling](../frontend/src/analysis/useTrackingJob.ts) suspends while a foreground edit is busy and resumes with the accepted setup. See [report read checks](ReviewVerification.md#consistent-report-reads).

### When recorded analysis can start

[Analysis controls](../frontend/src/analysis/engine.ts) combine the hardware probe and the recovery preferences for Cars and its saved tracking repair.

Only operations that start analysis depend on these inputs. Finding a car requires an available detector. Explicit searches do not require automatic recovery to be enabled. Scanning gaps needs missed samples and an enabled recovery method. Normal tracking can proceed after the hardware probe fails using the available engine. Manual selection, Reselect car, playback and draft edits stay available. See [analysis readiness checks](ReviewVerification.md#analysis-readiness).

### Finding and selecting cars

The editor sends the setup version on `POST /api/videos/{id}/find`. The queue checks the source and setup before admission, before the worker builds the projection and after detection. It captures the same driving inputs used by tracking. A successful linked response echoes the setup alongside the Session, Run and source. Decoding and inference happen outside the recording lock.

A suggestion belongs to one frame and one accepted setup. An optional first outline check settles before the first automatic scan. Manual selection remains available. Changing setup invalidates prior suggestions, including late responses. Editing the draft while a pick is pending cancels that pick.

Selecting a card or clicking its camera box checks `HEAD /api/videos/{id}/setup`. A matching setup returns 204 with the owner and setup headers. The check does not decode video, read the tracking file or invoke detection. It prevents a selection based on an outdated outline without polling other windows. A peer edit after confirmation is checked again on job admission. See [scan verification](ReviewVerification.md#scan-and-selection-ownership).

### Driving boundaries for recorded jobs

The editor sends the displayed `X-RC-Setup` and `X-RC-Tracks` together for tracking, correction, retry and gap recovery. The queue validates both under the recording lock. A stale or missing setup on a linked recording returns HTTP 409 with `X-RC-Conflict: setup` before a worker starts.

Once accepted, the job owns the driving boundary, including any active camera projection, lens and matching floor grid. It uses that snapshot during projection and compares the effective boundary again on worker entry and immediately before rotating the saved tracks. Camera fitting and decoding take place outside the recording lock. Without an outline, the driving test is unrestricted. Finish marks and automatic check flags do not affect the driving test. The driver can change the finish while tracking and the resulting report uses the accepted finish.

A late conflict leaves the tracks and undo copy in place. The terminal job snapshot carries `conflict` with value `setup` or `tracks`. Both the admission and polling paths ask the driver to reopen the Run. Neither path repeats the job. See [verification and recovery](ReviewVerification.md#recorded-job-boundaries).

### Editing a saved track

The Session, Run and source identify the recording. A separate publication version identifies the tracks the driver actually reviewed. [Report reads and renames](../src/web/routes/results.py) return this opaque value in `X-RC-Tracks`. Send it with `PATCH /cars/{id}`, `POST /track` and `POST /recover` under the same recording. The first analysis sends `none` to assert that no result exists. Every linked write requires a version, including requests without editor headers. A conflict returns HTTP 409 with `X-RC-Conflict: tracks`. Reopen the Run and review the current cars before making another change.

The [recording store](../src/web/services/recording_store.py) combines the link ID, file identity, modification time and track contents. Replacing a file with identical data still changes the version. Recalibrating the same tracks does not. A cache hit carries the version for the cached measurements. On a cold read, the server checks the bytes used for measurement and looks for a replacement before responding. [Tracking jobs](../src/web/services/tracking_jobs.py) check the version at admission, when work begins and again before publication. Publication and rename use the same Studio instance's recording lock.

The client keeps the version with each report object and draft basis. The value stays out of measurements, JSON and CSV exports. Saving a name updates both the local report and its version. Automatic calibration refresh can update measurements only for the same publication. A job completion resets the editor from the newly loaded report. See [concurrent report checks](ReviewVerification.md#concurrent-report-edits).

## Reading a Run on the development branch

The [Run list](../frontend/src/activity/RunList.tsx) offers the timing journal when the Run has timing data, and a report for each tracked source. A single Run can have both. They can describe the same driving, so the client keeps their totals separate.

The saved view starts with `GET /api/activities/{session_id}/runs/{run_id}/metrics?source={link_id}`. It loads samples from `/laps/{track}/{number}` only for selected laps, pinned to both returned revisions. The full `/report` route remains available for an offline snapshot. All three identifiers must match the active catalogue before and after measurement. [ReportSource](../src/web/services/recording_store.py) can read the saved observations and camera setup without acquiring a media path. Playback, editing and tracking require a verified Recording. The client checks the returned identifiers before presenting the same lap comparison workbench. Returning from a failed read refreshes media availability.

The [measurement service](../src/web/services/result_service.py) derives lap and speed data from the current observations. A timing line alone can provide laps without speed. For calibrated results, a successful measurement with the original video saves the fitted ground matrix, lens and per-frame registration in `studio/{link_id}/report-motion.npz`. [Projection storage](../src/web/services/report_projection.py) binds this data to the source, range and camera setup. Rendering a different preview can replace `alignment.npz` independently. A missing or stale projection requires opening the report again with the original recording. A read can repair a missing summary. It cannot adopt a different result or change the original observations.

A finish or driving boundary changes the Run setup. Neither defines the camera fit. The saved projection uses a separate geometry key covering the owner, recording link and range, video metadata, camera marks, scale, lens and selected grid. Both online alignment and offline review use the [same rule](../src/core/bird.py) for a finish drawn on another frame. When that frame falls outside the analysis interval and differs from the reference, offline review requires registration for that specific frame. Removing such a line drops its extra transform in memory before classifying the camera as fixed or moving. A waiting report rechecks calibration and reads its tracks after acquiring the projection lock, so an obsolete measurement cannot overwrite newer offline geometry.

This experimental archive replaces the previous `report-motion.npz` format. Open a calibrated Run once with its original recording to prepare it. A Run with only timing data needs no projection. See [offline geometry checks](ReviewVerification.md#offline-geometry-after-setup-edits).

Studio keeps no report cache. Every report read measures the immutable samples with one setup revision, so the body always matches its version headers. The read checks the binding and both versions again before it returns. A reader that waited for the projection lock cannot replace geometry saved for a newer setup revision. See [reopening a measured report](ReviewVerification.md#reopening-a-measured-report).

[Session list and detail reads](../src/web/services/activity_workspace.py) start with the requested Sessions and their ordered Runs. The [catalogue](../src/web/services/activity_catalogue.py) reads timing markers by Session using the existing `run_session` index. The same transaction reads recording views only for requested links. A timing-only Session needs neither the recording table nor a videos directory. An empty Session skips both lookups.

For linked Runs, [RecordingStore](../src/web/services/recording_store.py) matches exact filenames against real directory entries. Only matching media files are assigned asset IDs. Each view still checks its own file stamp and report on every request. A missing or inaccessible media directory leaves those sources unavailable while saved timing remains readable. A missing binding or a binding to a different asset is a catalogue error. See the [media discovery checks](ReviewVerification.md#session-reads-and-media-discovery).

| Input | Identity and clock | How the workbench reads it |
| --- | --- | --- |
| Linked recording | The link identifies one view and its inclusive frame bounds. Several links can share a media asset. A car index belongs to that analysis only. | The editor reads the view and its results. The [recording adapter](../frontend/src/analysis/workbench/session.ts) retains the source frame clock. Local traces use the measured lap start and end, including fractional seconds. |
| Saved or live timing | Session and Run identify the journal. Stint ID and passage number identify a lap across vehicle edits. Capture timestamps determine duration. | The Run metrics read returns every passage. [RunAnalysis](../src/web/services/run_analysis.py) answers traces by Stint and passage. Video remains optional. |

Both paths feed [the same lap and row model](../frontend/src/analysis/metrics.ts). The UI can display and compare laps without choosing an endpoint. A timed lap retains its address after reassignment. Its display name and ordinal follow the latest roster. Changing the view or the Session and Run pair resets selection and cancels pending reads. Stopping capture keeps the same Run open. The last complete result remains visible if a later read fails.

The recording adapter owns the [replay index](ReviewVerification.md#short-clip-on-a-long-recording). Each immutable sample array is a weak cache key. Replacing the array after a correction gives the editor and saved report a fresh index. The player can read a raw sample marked lost. Metrics use observed samples only. Both address absolute source frames, with an exclusive upper bound for range reads. Continuous samples support direct lookup from their first frame. Sparse samples use binary search, so a late clip needs no storage for earlier frames.

The [metrics hook](../frontend/src/analysis/useMetrics.ts) reads the whole Run. It reads an open Live capture again every 1.1 s until the server reports `open: false`. An equal answer leaves the tables alone. A failed read keeps the last values and names the error.

For a single live update with the same roster, the client appends new passages and copies only affected vehicle rows. After paging, a failed read, a stop or a roster change it rebuilds from the complete journal. The [lap picker](../frontend/src/analysis/workbench/LapPicker.tsx) groups 32 buttons at a time so Chrome can skip layout for distant groups while preserving native keyboard traversal. Each car's growing tail participates in layout to keep the scroll range current.

Each comparison keeps up to six trace requests. Selecting another lap reuses completed and pending reads for laps still selected. Removing a lap cancels its request. A failed read is discarded so retry can keep successful traces. A result can update the charts only while the same selection is active. Closing the comparison releases its traces.

The recording editor keeps a [frame index](../frontend/src/analysis/workbench/session.ts) per sample array using the [same weak keys](../frontend/src/replay/paths.ts) as frame lookup. Each slot references an observed sample or stays empty. A change of link remounts the editor. Changing the frame count resets the index. Corrections and recalibration must replace affected sample arrays. Lap times, calibration, limits and the field-wide speed scale come from the current report on each open. The scoped analysis controller keeps its own display state and computes colors for visible paths.

## Session navigation

Studio opens [Sessions](../frontend/src/activity/ActivityWorkspace.tsx) at once. Studio checks the tracking queue while the workspace loads the Session catalogue, Events and tracks. Only the workspace reads the catalogue. Job and camera recovery can both use that read as soon as it succeeds. Editing requires all three libraries. An idle launch leaves recording details and offline results unloaded.

The workspace distinguishes a pending catalogue from an empty one. **Reload** discards the previous links before requesting replacements. A failed catalogue read leaves the queue available for retry. A failed queue read leaves the Session list usable. Once Studio matches the queue against the catalogue, it clears the queue. Rejoining an active camera cancels pending job, video and result reads, including a manual report open. Signing out also clears recovery state.

### Ownership across views

[Session navigation](../frontend/src/activity/useSessionNavigation.ts) lives in Studio while the page is open. It owns the home tab, selected Session, search filter, active view and return target. Only one review can be active.

| View | Address | How return works |
| --- | --- | --- |
| Saved timing | Session ID and Run ID, with the title for display | Read the journal directly and return to that Run without requiring a recording. |
| Live | Session ID reported by the camera or chosen in the picker | Keep the previous home selection until the driver leaves Live. Use the camera's Run ID if one exists. |
| Recording | The last successfully opened source link, including its Session ID and Run ID | Return to that exact link, even if another view shares its file or the list order changed. |

An active view shows the Sessions tab. **Back to runs** selects that tab and the owning Session together. If discovery loses the camera before it can identify its Session, the previous tab and selection remain available. Signing out clears the view, filter, selection and return target.

[Opening a recording](../frontend/src/library/openRecording.ts) reads metadata, verifies the requested link, fetches any report and checks draft compatibility before Studio changes the view. Camera takeover invalidates pending reads. An earlier request can no longer replace Live or surface an obsolete error. An import already saving can still finish its write. Once the editor opens, the workspace discovery component unmounts and a late discovery response cannot interrupt editing.

### Browsing while libraries load

[The catalogue hook](../frontend/src/activity/useActivityCatalogue.ts) loads Sessions independently of Events and tracks. A successful Session list enables search, selection and, on desktop, saved **Run data**. A failed list offers **Reload**. Only a successful empty list shows the first Session invitation. The client clears old event names and track revisions on reload.

On first open and explicit reload, all three reads start together. Studio keeps the last successful Events and tracks in memory while the page is open. On return from the editor, the fresh Session request asks for the library versions with `X-Check-Libraries: 1`. Each matching version allows reuse of that library. A missing or changed version requires a fresh read of that library. Local edits to either library and a reload discard the snapshot.

Each library returns its version and contents from the same database snapshot. Optional version checks use a zero SQLite lock timeout. If a library is unavailable, the server can omit its version and still return Sessions. The track check reads stored revisions without decoding map geometry. Large revision histories still incur a scan.

Until both supporting libraries arrive, the same list stays read-only. Editing, import, recording reports, vehicle tools and starting a camera wait for the full workspace. A late response leaves an open timing comparison mounted. Library errors stay separate from editing errors so switching Sessions cannot clear **Reload**. The notice returns with the list after timing review.

### Recovering a live Session

The Session selected at home can default to the first list entry. A live camera can only open the Session identified by its status. The workspace keeps these IDs separate until the driver returns from the camera.

Live can open while Events or the track library is pending or unavailable. The workspace keeps their loading state and any error for the return home. A late response leaves the camera mounted. A failed Session catalogue blocks recovery and takes priority over errors from the other libraries. **Reload** retries the reads without sending a camera command.

[Camera recovery](../frontend/src/activity/CameraSessionRecovery.tsx) checks for an active camera immediately. If the initial list lacks its Session, recovery reads the details once and checks the returned ID and Run list. A failed or timed out read offers **Retry**. While waiting, recovery checks for a stop or switch once a second. A change of Session cancels the old lookup. A stop returns to the previous selection.

When the details arrive, recovery immediately confirms that the camera still belongs to that Session before adding it to the list. LiveCamera then takes over status reads with its usual 200 ms interval. The preview reads frames independently. Recovery never sends a capture command.

### Returning to a Session

The driver can inspect timing and a recording from the same Run. Timing and Live change the view inside ActivityWorkspace. Opening a recording replaces ActivityWorkspace with a separate editor. On return, the workspace reloads Sessions, checks for a running camera and [validates the editing libraries](ReviewVerification.md#recording-return-and-library-validation). Links, report availability and the current vehicle summary are read again.

Only [SessionRail](../frontend/src/activity/SessionRail.tsx) subscribes to changes in the [search filter](../frontend/src/activity/sessionSearch.ts). A desktop filter never limits the phone picker. Saving a Session or Run, importing a video, removing a Session, restoring an item and signing out clear the filter. The library **Reload** button keeps the filter. A browser refresh starts a new in-memory search.

**Back to runs** records a [return target](../frontend/src/activity/runReturn.ts) with Session ID and Run ID. The editor adds the last successfully opened link ID. Saved timing and stopped Live timing return to **Run data**. After an interrupted stop, the client waits for the refreshed catalogue before looking up the Run.

The read-only list can focus a timing action immediately. For a disabled recording it focuses the Run heading and keeps the loading notice or retry action visible while scrolling. When editing becomes available, focus transfers to the recording only if the heading still has focus and the driver has not interacted with the page. A missing link falls back to the Run heading and a missing Run to the Runs heading. Changing Session or rejoining the camera cancels the return. The recording API still accepts a link as a video ID. Calibration and reports remain separate for each linked view.

For [long lists](ReviewVerification.md#long-run-list-layout), the browser may skip layout of distant Runs. Notes and the last 24 Runs keep their actual heights. The list retains all controls for keyboard navigation and browser search.

On return, an `IntersectionObserver` watches the single focused control. If layout changes such as a [late vehicle summary](ReviewVerification.md#return-after-a-late-vehicle-summary) move it outside the viewport, Studio scrolls it into view without moving focus. A key press, pointer press, wheel gesture, loss of focus or departure from the list ends observation. Browser scroll anchoring during layout can change the scroll offset without any driver input.

### Opening a recording

[Studio](../frontend/src/Studio.tsx) opens the editor with a selected source and the available sources in its Session. Each [choice](../frontend/src/activity/model.ts) carries the Session ID, Run ID, link ID and display name. The editor and its in-memory draft use the full Session, Run and link key. The original filename stays on the video.

[Editor navigation](../frontend/src/flow/navigation.ts) owns the visible screen, the current tool and the destination after calibration. A report can cover a pending selection. Starting calibration from that report leads back to the report, while starting in Cars leads back to Cars. Switching between Scale and Finish preserves that decision. The guide, grid controls and save actions use the same destination. [Range edits](../frontend/src/analysis/range.ts) store both endpoints and the correction flag together. A rejected edit leaves the car boxes and playhead untouched.

[Draft selection](../frontend/src/analysis/carSelection.ts) owns boxes, the highlighted box and any drawing in progress. [Recording playback](../frontend/src/replay/useRecordingPlayback.ts) owns the setup playhead. A completed job resets the draft boxes from the new report.

A box copied from the report or explicitly picked to correct its only car carries a local `reportId`. A new box can reuse a displayed number without inheriting that link. A report rename reaches only linked boxes still using the inherited name. [Resume eligibility](../frontend/src/analysis/trackingRequest.ts) checks the link and interval for both the button and the outgoing request. Only ID, name and geometry leave the editor for each box. The API and worker independently reject a different car ID before joining samples. The link is local to a report and cannot establish a vehicle's identity across Runs.

Replay uses absolute source frames. A car may enter the recording late, leave early or have no stored row at a given frame. [Frame lookup](../frontend/src/replay/paths.ts) returns only an exact match from ordered samples. The setup canvas and the desk both use this rule. A predicted row can carry a candidate box. An absent row supplies neither a position nor a speed.

[Frame data](../frontend/src/replay/frameData.ts) groups consecutive frames without measurements for gap navigation in the Cars step. Absent rows and saved misses both open a gap. Recovery can inspect only the latter. Coverage in the saved report still describes the fraction of recorded samples that were observed. See [sparse replay checks](ReviewVerification.md#sparse-replay).

The finish dialog can open over an existing report. While loading the map or editing the line, the report stays mounted and ignores input. Cancel restores the triggering control and playback position. A successful refresh advances the [report revision](../frontend/src/calibration/useReportRefresh.ts) so the controller loads the new measurements. See [editor navigation checks](ReviewVerification.md#editor-navigation-and-return).

The two report requests still use `/videos/{video_id}`. In Studio the parameter identifies a source link. For each request, [RecordingStore](../src/web/services/recording_store.py) resolves that link in the owner's catalogue before looking for its exact filename and checking the asset ID and file stamp. The resulting `Recording` supplies the original path and the link's private settings and result directory. Metadata and results resolve independently. A replacement between requests, or a Run removed while waiting for projection, invalidates the read. See the [paired checks](ReviewVerification.md#linked-report-open).

Startup checks queued jobs in order and picks the first one with an available link. Both recovery and manual navigation validate the returned link ID and clip start before requesting results. The selected Session and the current report change only after a successful load. Returning home disposes the workbench and refreshes the catalogue.

After submission, [the client](../frontend/src/analysis/trackingJob.ts) checks the returned job ID and source before displaying progress or offering cancellation. Every [poll](../frontend/src/analysis/useTrackingJob.ts) must match both the job ID requested and the selected link. On a mismatch the editor stops polling, retains the current report or selection, and displays a warning. It sends no cancellation request on its own. See the [tracking job checks](ReviewVerification.md#tracking-job-identity).

Each video import uploads one asset before writing the catalogue. The destination determines which command follows.

* On the empty workspace or the Session list, the client sends the local date, proposed Session name and asset ID to `POST /api/activities/import`. This creates a Session with Run 1 and its first source.
* On an open Session, a drop or **Add run from video** sends `version` and `asset_id` to `POST /api/activities/{key}/runs/import`. The server appends a named Run and its first source in one transaction. The Session version advances once. A stale version returns 409 and a failed write leaves no partial Run.
* Inside **Link video**, a drop selects media for an existing Run. **Add source** confirms the interval.

The editor opens the new source from the saved Session. If a catalogue write fails, the uploaded asset remains available in **Link video**.

## Runtime and dependencies

Studio runs a React client and one FastAPI process. [The application factory](../src/web/api.py) creates one recording store, one tracking queue and one result service per application instance. Desktop requests use the local owner. Server requests resolve the owner from the authenticated session. The client never chooses an owner directory.

```text
Desktop host or browser
    Studio
    ├── ActivityWorkspace                  arrange outings and choose maps
    ├── Workspace                          prepare one recording view
    └── AnalysisDesk                       display results for one Run source
                │
              HTTP
                │
    FastAPI route modules
    ├── activities  → ActivityWorkspace → ActivityCatalogue → SQLite
    ├── track maps  → TrackLibrary                          → SQLite
    ├── recordings  → RecordingStore                        → media and setup
    ├── tracking    → TrackingJobs → CV engine              → raw tracks
    ├── results     → ResultService → measurements          → RecordedAnalysis
    └── exports     → ResultService → JSON or CSV
```

Arrows show the main calls and outputs. Several services share the recording store. The [domain](../src/domain) holds immutable values and invariants. It imports no web framework, storage driver or vision engine.

The service layer still lives under [src/web/services](../src/web/services). It combines application logic and local infrastructure. For example, the track library validates a recording through the store and uses SQLite directly. Keep these concrete dependencies here while there is a single storage implementation. New analysis rules that need only measured values belong in the domain or analysis package.

## Identity and ownership

```text
Event                   optional grouping for many visits
  └── ActivitySession   one visit, one local date, optional revision
        └── Run         one outing, ordered within the visit
              └── SourceLink
                    ├── asset_id  → original recording
                    └── id        → private setup and output folder

DigitalTrack            venue
  └── TrackLayout       course configuration
        └── TrackRevision   fixed outline in metres, optional provenance
```

* **Event and activity.** A driver can create an [ActivitySession](../src/domain/activity.py) before recording anything. Changing its title, Event or Run order preserves the IDs. A blank Run name becomes `Run 1`, `Run 2` and so on within that Session. The initial number is the next position. The server skips occupied names without regard to case. It saves the name once.
* **Original recording.** [RecordingStore](../src/web/services/recording_store.py) derives the existing media key from the filename. A link also records the filename, byte count and modification time. These fields detect common replacements. They cannot prove content equality. Renaming the file can break playback.
* **Recording view.** Each link ID doubles as the video ID for that view in the recording API. Two links to one asset get independent settings and results. The original video remains in the library. The view bounds constrain tracking and preserve the original frame clock. They do not create a trimmed video file.
* **Measured report.** The result JSON payload describes the vehicles, laps, telemetry and optional track for one result. Vehicle identity scopes lap numbers. The catalogue stores activity metadata and links. Measured participant data stays with analysis results. Adding a camera creates no official lap count.
* **Media discovery.** Upload and list operations return asset IDs. Only an attached Run source can authorize analysis, playback or export. The API leaves historical ZIP archives untouched.
* **Digital Track.** A Session may pin a published [TrackRevision](../src/domain/track_library.py) by ID. Revision numbers are local to a Layout. Publishing v2 preserves a Session pinned to v1. An ordinary measured Track contains the reference path for a particular result. Matching revision IDs alone cannot align two cameras.

### Moving existing features to Run ownership

The catalogue and the timing journal agree on Session and Run IDs. Every recording operation resolves a link to its owning Run. An asset may belong to several outings.

| Driver action | Authoritative record | What to keep local to the source |
| --- | --- | --- |
| Return to an outing, resume Live or reopen saved timing | The owner's Session and Run, even if no media exists | Camera connection and optional clips |
| Review one camera or edit a clip | The selected Run's source link | Frame bounds, calibration, drafts and measured report |
| Review a timed lap | Run, Stint and passage number | Video coverage and frame clock of each linked camera |
| Reopen an old snapshot | Snapshot ID and archived result | Optional playback against the saved source stamp |

[Recording.read_tracks](../src/web/services/recording_store.py) checks each linked report against the selected view before measurement, export, rename, resume or gap recovery. Two Runs can share the same asset and frame range, so file identity alone is insufficient. The legacy raw path still accepts results without a source ID. The [client](../frontend/src/library/recording.ts) checks the response link on open, job completion and calibration refresh. A mismatched report cannot replace the current editor. See [report identity checks](ReviewVerification.md#report-identity).

Move one workflow at a time. Keep the selected Session, Run and optional link together through navigation and recovery. Translate the link to the historical video parameter only at the recording API. Keep the shared lap display independent of the storage format. A timing journal and a camera report can describe the same crossing, so retain their provenance and separate totals. Check each change with a Run without video, two links to one file, two cameras on one Run and an archive without its original media. These changes require no rewrite of existing catalogues or archives.

## One recording across two Runs

Suppose an original recording has 2400 frames. Use frames 0 through 1199 for the first outing and 1200 through 2399 for the second. Both endpoints count. Frame 1200 in the second view retains its original timestamp.

1. The [activity dialog](../frontend/src/activity/ActivityWorkspace.tsx) loads activities, Events and tracks together. It aborts obsolete reads. A submitted edit carries the current version. The dialog replaces the saved activity with the server response.
2. [ActivityWorkspace.attach](../src/web/services/activity_workspace.py) resolves the original recording for the owner and checks that at least two frames lie inside the interval. Repeating the same link for the same Run, unchanged recording and bounds returns the existing view. A different Run gets a new view.
3. The service copies available camera and timing settings. A whole recording can also receive a private copy of the alignment cache. [Projection](../src/core/bird.py) rechecks the key before reuse. Every new link starts without measurements, even when the original has results.
4. The service checks the source again. [ActivityCatalogue](../src/web/services/activity_catalogue.py) saves the activity and recording binding in one SQLite transaction. If saving raises an exception, the service attempts to remove the unpublished view folder. A process interruption may leave an orphan folder.
5. The editor opens the link ID. [Tracking routes](../src/web/routes/tracking.py) enforce the interval and pass the job to [TrackingJobs](../src/web/services/tracking_jobs.py). Successful publication replaces only that view's tracks. A sibling view and the original retain their previous results.
6. [ResultService](../src/web/services/result_service.py) reads the selected tracks and calibration, computes the report and wraps it in `RecordedAnalysis`. The [CSV writer](../src/analysis/trajectory_csv.py) consumes the typed view alongside the original rows. JSON preserves the existing payload.

## HTTP contracts

Paths below are relative to `/api`. See [activities](../src/web/routes/activities.py), [track publication](../src/web/routes/track_library.py) and the running application's `/openapi.json` for request fields.

```text
GET POST    /events
PUT         /events/{key}
GET POST    /activities
POST        /activities/import
GET PUT     /activities/{key}
POST        /activities/{key}/runs
POST        /activities/{key}/runs/import
PUT         /activities/{key}/runs/{run_id}
PUT         /activities/{key}/order
POST        /activities/{key}/runs/{run_id}/sources
POST        /activities/{key}/trash
POST        /activities/{key}/runs/{run_id}/trash
GET         /activity-trash
POST        /activity-trash/{entry}/restore
GET POST    /track-library
POST        /track-library/{track_id}/layouts
POST        /track-library/{track_id}/layouts/{layout_id}/revisions
```

An activity starts at version 1. After each mutation, use the returned version. A stale edit returns 409. Reload and reconcile changes before resubmitting. Creating an Event, Session or Run issues a new identity. After a lost response, read the catalogue before repeating a create request. The retry guarantee for an identical source link is narrower.

`GET /api/videos` lists original media. Opening a linked view through `GET /api/videos/{video_id}` adds `source_start` and `source_end`. Check for the presence of the first field because zero is a valid start. The default [recording store in Studio](../src/web/services/recording_store.py) rejects raw asset IDs for analysis and export.

## Trash and restoration

Both move commands accept the displayed Session version. The queue blocks removal of any source currently being tracked and checks source availability again when admitting a job. A stale version or a busy source returns 409.

The catalogue saves a snapshot of the selected rows and recording bindings in one private Trash entry before committing their removal. For one Run it also records the original position and advances the parent version. Whole Session removal leaves any previously removed Runs separate. Ordinary source lookups cannot open a removed view. Media and analysis files stay in place.

A restore consumes the entry once. Restoring a Session advances its version. Restoring one Run inserts it at its former index in the latest Session, or at the end if the list is shorter. This preserves subsequent edits. A missing parent returns 409 until the Session is restored. A repeated restore returns 404. Refresh the catalogue and Trash after an interrupted request.

## Persistence and recovery

```text
local_data/
    run-library-v9.sqlite3     events, activities, runs, run_sources, setup, analysis, analysis_track, lap, activity_trash, tracks, layouts, revisions, registrations, timing and identities
    videos/                 original media
    studio/{link_id}/       tracks-{analysis}.json, report-motion.npz, alignment.npz, bird-*.jpg, preview.mp4
    sessions/{id}.zip       historical archives only
```

**Write boundaries.** SQLite serializes writers of the one library. The Session version protects edits to the ordered Runs and their sources. The track service reserves its writer before allocating the next revision number. The application checks the published revision when saving an activity. The database and the files have no shared transaction. Preserve the entire library when backing up or restoring.

**Worker lifetime.** Detection and tracking use one worker per application. Job history is temporary. A cancellation request signals the worker. The worker checks cancellation before publication under the recording lock. Never reacquire that regular lock inside a recording guard or wait for worker shutdown while holding it. The projection lock protects a different operation. See [queue guarantees](TrackingQueue.md).

**Failure handling.** [Publication](../src/web/services/result_service.py) writes a new samples file and commits its analysis row. The previous analysis stays current until that commit. Startup removes samples files that no row names. When the activity catalogue is unreadable, preserve it and inspect a copy. Never use a raw asset ID as a fallback for a missing view.

**Rollback.** Stop Studio and preserve a copy of the complete experimental library, including SQLite journals. Use `5186a9e` with a copy of the original library. Changes made in the experimental catalogue stay there. See [the recovery procedure](ActivityWorkspace.md#storage-and-recovery).

## Where to extend the system

* **Another timing source.** Keep provider IDs and clock conversion in an adapter. [SourceLink](../src/domain/activity.py) describes one video file. Give another source its own type and an explicit unknown clock offset, and preserve missing channels. See [race data rules](RaceDomain.md).
* **Another track surface.** A published outline can contain excluded islands. Tile spacing is optional metadata. The UI publishes calibrated Track Limits. The API also accepts a metric outline without a tile grid. Keep map editing separate from calibration.
* **Moving a camera.** Preserve each recording's calibration. A future registration should name the source calibration and target revision, then record validated coverage and independent error. Compare spatial traces only after alignment and direction checks. A shared distance axis also needs a common path and timing reference. Follow [the mapping plan](DigitalTrack.md).
* **Larger libraries.** The dialog loads full catalogues. Measure response size, database reads and render time before introducing pagination. Keep frame arrays out of activity documents and avoid rescanning telemetry for summaries.

## Verification map

Use [incremental checks](Development.md#choose-a-check) while editing. For release verification run `python dev.py release` and follow [the private comparison procedure](RaceDomain.md#regression-procedure).

* [Activity values](../tests/test_activity.py) and [API cases](../tests/test_activity_api.py) cover identity, default names, split clips, cancellation, conflicting edits, failure recovery and owner boundaries.
* [Track library tests](../tests/test_track_library.py) check metric geometry, revision history and ownership. [Analysis contracts](../tests/test_analysis_contract.py) protect original formats.
* [Activity browser checks](../frontend/tests/runActivities.mjs) cover bilingual navigation, linking, reopening and revision pinning. [Desk checks](../frontend/tests/runDesk.mjs) compare telemetry in both unit systems. Neither fixture establishes physical registration accuracy.
