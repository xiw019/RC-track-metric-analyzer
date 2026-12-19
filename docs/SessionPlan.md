# Sessions, Runs and Assets

**Product plan · 16 December 2026**

The [activity workspace](ActivityWorkspace.md) implements S1 through S3 and the catalogue portion of S4. Users explicitly link recordings and submit edits. Quick import creates a new Session and Run 1. Every analysis belongs to a Run. [Continuous timing](ContinuousTiming.md) extends this model for live practice. Each car has its own Stints inside a shared Run. Automatic grouping of imported clips, draft autosave, camera registration and combined analysis remain proposals.

Read the [engineering handoff](../HANDOFF.md) for the current implementation and the next task. [Digital Track](DigitalTrack.md) defines how recordings from different cameras can share a map. The [race data guide](RaceDomain.md) describes what already works.

## Decisions from the design discussion

* A **Session** represents one activity. A driver can create it before uploading anything, give it a name, date and track, then return to it as a workspace.
* An **Event** may group several Sessions. A driver never needs to create an Event to practice.
* A **Run** represents one continuous period of driving within a Session. A Session can contain several Runs. Recording boundaries do not establish where the driver stopped.
* Videos and generated data are **Assets**. Keep the original inputs distinct from derived results. Computer vision is one source of observations.
* A **Digital Track** gives different recordings a common physical frame. The initial focus is Mini Z. The same model must accommodate other electric touring circuits, including carpet and asphalt without a tile grid.

The workflow, field names, phase order and storage options below are recommendations. This document grants no permission to change production behavior, migrate libraries or publish a release.

## A Thursday at A Track

A driver creates *Thursday Practice*, chooses A Track and enters the date. There is no Event. The driver imports three videos from three outings. Offer one Run per video by default and show the proposed grouping before import.

```text
Thursday Practice                         Session
    A Track / Layout A / Revision 1       Track reference
    Run 01    Morning setup               Camera A
    Run 02    New rear tires              Camera B
    Run 03    Suspension adjustment       Camera A in a new position
```

Each linked source opens its own tracking and analysis workspace. A future Session overview could compare the three outings. A change of camera position requires another registration. The track identity stays the same.

If the camera split Run 02 into two files, attach both to Run 02. If it recorded all three outings in one file, link three disjoint ranges to the same source. A second camera on Run 03 supplies another view of the same driving. Counting its laps twice would inflate the Session total.

For a concrete test, link frames 100 through 399 of Asset A to Run 01 and frames 400 through 899 to Run 02. Frame 400 belongs only to Run 02. Adding Asset B as another view of Run 02 leaves the Run count unchanged. A lap starting at frame 420 in A retains that source frame even if playback begins at 400.

## Ownership and identity

```text
Event     optional parent of Sessions
Session   owns zero or more ordered Runs
Run       owns source links, participants and analysis revisions
Link      selects an Asset, an optional interval and a time mapping
Asset     belongs to a library owner and may have several links
Layout    belongs to a Track and has immutable published revisions
Legacy ZIP  retains a historical result outside the current workflow
```

**Session.** Give each activity its own stable ID. Suggested fields include name, local activity date, kind, notes, optional Event and optional Track reference. Keep activity date separate from creation time. Support practice, testing, qualifying and race. A venue name is enough to begin. Selecting a map can wait.

**Run.** Use a stable ID independent of display order. Capture optional time, notes, participants and setup at the time of driving. Allow several cars. Use a Run participant ID to distinguish cars with identical names. A reusable driver or vehicle profile may be linked later. Keep lap numbers local to the participant and Run. Preserve the result revision when referring to a historic lap.

**Source link.** A Run can start empty, accept timing alone or combine several sources. Preserve inclusive source frame bounds and the source time origin. A separate mapping relates each source clock to the Run clock. Unknown synchronization stays unknown. Do not merge tracks or count overlapping observations until the correspondence is established. Use one selected timing result per participant for summaries.

**Assets.** Keep the recorded video, timing log or external telemetry as source data. Store derived trajectories, projections and computed telemetry with input identities, revisions and processing settings. Keep mutable calibration and timing choices versioned separately. Replacing bytes under an old filename must invalidate dependent references. Detaching a link must leave shared files and historical snapshots intact.

**Track.** A Track represents a venue. Its Layout identifies a physical course. Pin the published geometry revision and timing configuration used by each analysis. A particular camera calibration belongs to its source view. Shared geometry, reference paths and timing definitions belong in the [track library](DigitalTrack.md). The scale of a car belongs with the vehicle.

## What changes when a driver edits data

* Renaming a Session or reordering Runs changes metadata only.
* Moving a timing line makes dependent laps and timing summaries stale. Keep the original trajectories.
* Changing a camera calibration requires reviewing the projected geometry, registration and measurements. Reuse pixel tracks only if their inputs, including any tracking mask, are unchanged.
* Publishing another map revision leaves existing analyses pinned. Offer an explicit comparison or recomputation before adopting it.
* Losing the source video disables playback for that source. Preserve available results and snapshots, including their provenance.

## Proposed user experience

1. Open **Sessions**. Create an empty activity or use quick import to create one with a default Run. Let the driver choose a Track later.
2. In **Runs**, review suggested grouping, choose source intervals and add cameras. Keep an ordinary single video import short.
3. In **Track**, select a known Layout or build a draft. Review registration for each source. A missing map should still allow timing and ordinary replay.
4. In **Analysis**, retain the existing Run workbench. Add a separate Session summary for lap counts, best times and consistency. Compare eligible Runs only. Explain exclusions, missing values and differences in timing rules.
5. In **Assets**, show which sources and results each Run uses. Save workspace edits automatically once persistence is reliable. Offer exports from the measured Run.

A future Session dashboard, Garage, Event manager and new navigation need separate UI review. Preserve the current interface, themes, language support and quick import during the architecture work.

## Compatibility and recovery

[Session](../src/domain/race.py) is a measured read model. [RecordedAnalysis](../src/analysis/recorded.py) retains the original payload. Recording, measured Session, saved ZIP and [ActivitySession](../src/domain/activity.py) IDs have different lifetimes. Keep them separate even when some values happen to match.

* Keep [historical ZIP support](../src/web/saved_sessions.py) isolated behind the explicit compatibility option. Studio exposes neither archive routes nor direct recording analysis.
* Offer a read only preview of how existing recordings could appear as activities. Require an explicit adoption step before writing associations. Repeat adoption safely without creating duplicate links. Never infer a shared outing solely from a date, filename or snapshot title.
* Keep legacy recordings and their artifacts in place. Existing `tracks.json` is recording scoped. Before enabling multiple Runs on one recording, prove that processing one interval cannot replace results for another. Pin immutable derived results or isolate outputs by Run and revision.
* Autosave metadata independently of long jobs. Reject stale writes and discard late results whose input revision has changed. Cancellation, a crash or a full disk must leave the last complete revision readable. Keep source availability separate from access to stored analysis.
* The implementation uses SQLite for activity and Track catalogues. Store media separately and preserve the original library. See [recovery guidance](ActivityWorkspace.md#storage-and-recovery).

## Delivery sequence

Each stage is independently reviewable. Start with a fresh baseline and use the [verification checklist](../HANDOFF.md#verification-checklist). Keep each implementation stage in its own commit. Preserve original data on rollback.

### S1 · Activity and Run model

Introduce the smallest pure model that can express the Thursday example and source links. Test empty activities, optional Events, timing without video, shared clips, source ranges and overlapping lap numbers. Prove renaming and reordering preserve identity. No route, file or UI changes. Revert this isolated addition to roll back.

### S2 · Persistence and legacy access

Choose a catalogue after a recovery trial. Add create, edit, reopen and source association with owner checks. Test two users, interrupted writes, duplicate adoption, replacement files and missing media. Prove the old application can still open the original library. Roll back by disabling the new catalogue and retaining it for recovery.

### S3 · Workspace and result isolation

Connect one default Run to the current workflow before enabling multiple Runs. Prove rerunning one interval cannot overwrite another, cancellation preserves the last good result and switching Sessions cannot display stale work. Exercise both languages and the quick import path. Roll back to recording navigation while keeping the new metadata.

### S4 · Digital Track and registration

Match a recording to a reviewed physical layout before comparing driving lines. Follow the [recognition architecture](DigitalTrack.md#recognition-architecture) for candidate selection and rejection. Each camera retains a separate metric transform. Never combine clips based on course similarity alone.

Follow [the map delivery sequence](DigitalTrack.md#delivery-sequence). Establish a reusable map, manual alignment and an independent benchmark before enabling automatic acceptance. Keep local analysis available if a registration is missing, stale or ambiguous. Roll back by ignoring registration references.

### S5 · Comparisons across Runs

Start with compatible timing summaries. Add spatial overlays only for validated areas. Compare distance channels on one shared reference path. Verify that a second camera adds no laps, reversed travel blocks an incompatible comparison and missing telemetry stays absent. Disable combined views to recover ordinary Run analysis.

## Decisions still open

* How should a driver move a Run between Sessions after a quick import?
* Should a Session allow two Layouts when the venue changes the course during a visit? Prefer separate Sessions initially.
* Which source supplies official timing when a transponder and video disagree? Preserve both observations and their provenance.
* Which explicit action, if any, may remove unused media? How should a large library manage unused derived files?

Defer automated driver identification, live feeds, transponder integration, native mobile clients and tracker selection changes to separate work.
