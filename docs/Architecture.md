# RC Track Studio architecture

**Source version 0.4.8** · [Workspace walkthrough](ActivityWorkspace.md) · [Project checklist](ProjectChecklist.md) · [Engineering handoff](../HANDOFF.md)

Start with one Thursday practice at A Track. The driver takes three outings, moves a camera and wants to keep a report from the first setup. The visit owns three Runs. A recording supplies observations, a published map identifies a layout, and a saved report preserves the result at a specific time. Each has its own identity and lifetime.

## Session navigation

The development preview opens [Sessions](../frontend/src/activity/ActivityWorkspace.tsx) after authentication. Startup reads catalogue metadata and checks for active work. An active tracking job resumes in its editor. An idle launch leaves recording details and results unloaded.

[Studio](../frontend/src/Studio.tsx) retains the selected activity ID when the driver opens a Run. The [Run list](../frontend/src/activity/RunList.tsx) presents the links. Each available link supplies one ID and a display label to the report selector. The original filename stays on the video. Opening a different source keeps the current report mounted until the replacement loads successfully. Returning home disposes the workbench and refreshes the catalogue.

Standalone recordings have their own selector. Saved reports use the existing snapshot API and return to the archive list. No migration is required.

## Runtime and dependencies

Studio runs a React client and one FastAPI process. [The application factory](../src/web/api.py) creates one recording store, one tracking queue and one result service per application instance. Desktop requests use the local owner. Server requests resolve the owner from the authenticated session. The client never chooses an owner directory.

```text
Desktop host or browser
    Studio
    ├── ActivityWorkspace                  arrange outings and choose maps
    ├── Workspace                          prepare one recording view
    └── AnalysisDesk                       display live results or snapshots
                │
              HTTP
                │
    FastAPI route modules
    ├── activities  → ActivityWorkspace → ActivityCatalogue → SQLite
    ├── track maps  → TrackLibrary                          → SQLite
    ├── recordings  → RecordingStore                        → media and setup
    ├── tracking    → TrackingJobs → CV engine              → raw tracks
    ├── results     → ResultService → measurements          → RecordedAnalysis
    ├── exports     → ResultService → JSON or CSV
    └── snapshots   → saved_sessions                        → ZIP files
```

Arrows show the main calls and outputs. Several services share the recording store. The [domain](../src/domain) holds immutable values and invariants. It imports no web framework, storage driver or vision engine. The [analysis adapter](../src/analysis/recorded.py) depends on the domain. It lets the existing JSON payload and typed measurements coexist without converting every sample when a caller needs only lap counts.

The service layer still lives under [src/web/services](../src/web/services). It combines application logic and local infrastructure. For example, the track library validates a recording through the store and uses SQLite directly. Keep these concrete dependencies here while there is a single storage implementation. New analysis rules that need only measured values belong in the domain or analysis package.

## Identity and ownership

```text
Event                   optional grouping for many visits
  └── ActivitySession   one visit, one local date, optional revision
        └── Run         one outing, ordered within the visit
              └── SourceLink
                    ├── asset_id  → original recording
                    └── id        → private RecordingView and output folder

DigitalTrack            venue
  └── TrackLayout       course configuration
        └── TrackRevision   fixed outline in metres, optional provenance
```

* **Event and activity.** A driver can create an [ActivitySession](../src/domain/activity.py) before recording anything. Changing its title, Event or Run order preserves the IDs. A blank Run name becomes `Run 1`, `Run 2` and so on within that Session. The initial number is the next position. The server skips occupied names without regard to case. It saves the name once.
* **Original recording.** [RecordingStore](../src/web/services/recording_store.py) derives the existing media key from the filename. A link also records the filename, byte count and modification time. These fields detect common replacements. They cannot prove content equality. Renaming the file can break playback.
* **Recording view.** Each link ID doubles as the video ID for that view in the recording API. Two links to one asset get independent settings and results. The original video remains in the library. The view bounds constrain tracking and preserve the original frame clock. They do not create a trimmed video file.
* **Measured Session.** [The race model](../src/domain/race.py) describes the vehicles, laps, telemetry and optional track for one result. Vehicle identity scopes lap numbers. The catalogue stores activity metadata and links. Measured participant data stays with analysis results. Adding a camera creates no official lap count.
* **Saved report.** The [snapshot API](../src/web/saved_sessions.py) assigns a new archive ID. The ZIP owns a frozen payload and optional overhead image. Its `video_id` points back to the original or linked view for playback. The editor uses `EditorState` for transient display state.
* **Digital Track.** A Session may pin a published [TrackRevision](../src/domain/track_library.py) by ID. Revision numbers are local to a Layout. Publishing v2 preserves a Session pinned to v1. An ordinary measured Track contains the reference path for a particular result. Matching revision IDs alone cannot align two cameras.

## One recording across two Runs

Suppose an original recording has 2400 frames. Use frames 0 through 1199 for the first outing and 1200 through 2399 for the second. Both endpoints count. Frame 1200 in the second view retains its original timestamp.

1. The [activity dialog](../frontend/src/activity/ActivityWorkspace.tsx) loads activities, Events and tracks together. It aborts obsolete reads. A submitted edit carries the current version. The dialog replaces the saved activity with the server response.
2. [ActivityWorkspace.attach](../src/web/services/activity_workspace.py) resolves the original recording for the owner and checks that at least two frames lie inside the interval. Repeating the same link for the same Run, unchanged recording and bounds returns the existing view. A different Run gets a new view.
3. The service copies available setup files. Existing tracks transfer only when their full range fits the new bounds. It rewrites the result identity and tries to copy the alignment cache. [Projection](../src/core/bird.py) rechecks the key before reuse. A full recording result spanning both outings will seed neither half.
4. The service checks the source again. [ActivityCatalogue](../src/web/services/activity_catalogue.py) saves the activity and recording binding in one SQLite transaction. If saving raises an exception, the service attempts to remove the unpublished view folder. A process interruption may leave an orphan folder.
5. The editor opens the link ID. [Tracking routes](../src/web/routes/tracking.py) enforce the interval and pass the job to [TrackingJobs](../src/web/services/tracking_jobs.py). Successful publication replaces only that view's tracks. A sibling view and the original retain their previous results.
6. [ResultService](../src/web/services/result_service.py) reads the selected tracks and calibration, computes the report and wraps it in `RecordedAnalysis`. The [CSV writer](../src/analysis/trajectory_csv.py) consumes the typed view alongside the original rows. JSON preserves the existing payload. Saving a snapshot separately preserves the current report.

## HTTP contracts

The new workspace adds eleven paths. Paths below are relative to `/api`. See [activities](../src/web/routes/activities.py), [track publication](../src/web/routes/track_library.py) and the running application's `/openapi.json` for request fields.

```text
GET POST    /events
PUT         /events/{key}
GET POST    /activities
GET PUT     /activities/{key}
POST        /activities/{key}/runs
PUT         /activities/{key}/runs/{run_id}
PUT         /activities/{key}/order
POST        /activities/{key}/runs/{run_id}/sources
GET POST    /track-library
POST        /track-library/{track_id}/layouts
POST        /track-library/{track_id}/layouts/{layout_id}/revisions
```

An activity starts at version 1. After each mutation, use the returned version. A stale edit returns 409. Reload and reconcile changes before resubmitting. Creating an Event, Session or Run issues a new identity. After a lost response, read the catalogue before repeating a create request. The retry guarantee for an identical source link is narrower.

`GET /api/videos` lists original media. Opening a linked view through `GET /api/videos/{video_id}` adds `source_start` and `source_end`. Check for the presence of the first field because zero is a valid start. Keep `/api/sessions` reserved for version 1 snapshots. An unavailable recording can still have a readable archived result.

## Persistence and recovery

```text
users/{owner}/
    activities.sqlite3      events, activities, recording_views
    tracks.sqlite3          tracks, layouts, revisions
    videos/                 original media
    studio/{video_id}/      setup, projection cache, tracks.json, previous.json
    sessions/{id}.zip       metadata.json, results.json, optional bird.jpg
```

**Write boundaries.** SQLite serializes writers in each catalogue. The activity version protects the whole ordered document, including edits to different Runs. The track service reserves its writer before allocating the next revision number. The application checks the owner's published revision when saving an activity. Separate databases and files have no shared transaction. Preserve the entire library when backing up or restoring.

**Worker lifetime.** Detection and tracking use one worker per application. Job history is temporary and scoped to the owner. A cancellation request signals the worker. The worker checks cancellation before publication under the recording lock. Never reacquire that regular lock inside a recording guard or wait for worker shutdown while holding it. The projection lock protects a different operation. See [queue guarantees](TrackingQueue.md).

**Failure handling.** [Track publication](../src/web/services/track_publication.py) stages the candidate and rotates the backup before replacing the current file. Startup checks unfinished rotations. Snapshot saving compares input stamps before and after analysis. A conflict requires a fresh read. When the activity catalogue is unreadable, preserve it and inspect a copy. Original recordings and stored snapshot data have independent access paths.

**Rollback.** Stop Studio and copy the complete library, including any SQLite journals. Verify the copy before opening it with earlier code. Version 0.4.7 understands original recordings and the ZIP format. It cannot reopen the activity catalogue or resolve linked identities for playback. Keep the 0.4.8 library together for recovery. See [the recovery procedure](ActivityWorkspace.md#storage-and-recovery).

## Where to extend the system

* **Another timing source.** Keep provider IDs and clock conversion in an adapter. [SourceLink](../src/domain/activity.py) can describe timing and telemetry. An absent offset means synchronization is unknown. Preserve that state and missing channels. The current attachment API takes video only. See [race data rules](RaceDomain.md).
* **Another track surface.** A published outline can contain excluded islands. Tile spacing is optional metadata. The UI publishes calibrated Track Limits. The API also accepts a metric outline without a tile grid. Keep map editing separate from calibration.
* **Moving a camera.** Preserve each recording's calibration. A future registration should name the source calibration and target revision, then record validated coverage and independent error. Compare spatial traces only after alignment and direction checks. A shared distance axis also needs a common path and timing reference. Follow [the mapping plan](DigitalTrack.md).
* **Larger libraries.** The dialog loads full catalogues. Measure response size, database reads and render time before introducing pagination. Keep frame arrays out of activity documents and avoid rescanning telemetry for summaries.

## Verification map

Run `python dev.py check` and `python dev.py browser` separately. Use [development setup](Development.md) and [the private comparison procedure](RaceDomain.md#regression-procedure).

* [Activity values](../tests/test_activity.py) and [API cases](../tests/test_activity_api.py) cover identity, default names, split clips, cancellation, conflicting edits, failure recovery and owner boundaries.
* [Track library tests](../tests/test_track_library.py) check metric geometry, revision history and ownership. [Analysis contracts](../tests/test_analysis_contract.py) protect original formats.
* [Activity browser checks](../frontend/tests/runActivities.mjs) cover bilingual navigation, linking, reopening and revision pinning. [Desk checks](../frontend/tests/runDesk.mjs) compare telemetry in both unit systems. Neither fixture establishes physical registration accuracy.
