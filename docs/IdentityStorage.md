# Vehicle identity and streaming storage

## Decision

Coordinator baseline `dd02e5f`. Keep the existing branch and SQLite catalogue. Retain the desktop camera workflow, offline analysis, recording views and exports. Vehicle identity must survive a temporary loss of observations. A durable association must be inspectable after a restart.

```text
Vehicle in the owner library
    Session entry with local car number
        Stint in one Run
            Observation track A
            Observation track B after a confirmed return
            Laps and measured positions

Camera observations → attendance → identity resolution → Stint clock
                                             ↓
                                  practice storage service
                                             ↓
                              bounded batches → SQLite
```

A Vehicle is a durable library identity. An unknown car starts provisionally. A Session entry owns the number displayed on the timing board. That number remains the existing vehicle field in API responses. Keep the separate opaque identifiers stable across restarts. Cross Session recognition requires explicit evidence such as a registered transponder or a driver choice. Never match across owners or infer the driver.

A Run groups simultaneous activity. A Stint spans continuous driving by an entry. Several observation tracks may belong to that Stint. Raw samples stay attached to their original Stint and capture time. A reassignment changes the entry association and records the prior number. Reject stale corrections and collisions. The offline Vehicle value continues to describe one analysis result.

## Continuous learning plan

The aim is to recognise a car after a gap without transferring a rival's laps or teaching the system its own mistakes. Body shell, physical Vehicle, Session entry and driver are separate concepts. Paint identifies an appearance. A shell can move to another chassis and a driver can change cars. Keep manual ownership and transponder evidence separate from visual similarity.

### Boundaries

1. The camera produces measured boxes, palette fractions and chroma. The tracker owns local motion and tentative identities. Never train on predictions.
2. The domain owns appearance evidence, comparisons and confidence rules. It knows nothing about SQLite, image decoders or model files. The live service owns one gallery per open Stint. It can replace an observation track without replacing that memory. Store only measured summaries in memory. Release them when the Stint closes.
3. The live service owns admission and lap boundaries. It may delay admission within the existing capture time budget. Preserve completed laps and restart the provisional clock at each confirmed return. Never backfill gaps, rewrite an admitted identity or propagate gallery changes into an earlier result.
4. The existing SQLite catalogue owns saved entries, corrections and boundaries. The current Session recall rule remains separate. Offline analysis keeps its own fitted gallery for each analysis. No live samples enter offline training automatically.

### Delivery gates

* **P0.5e · Domain and live service.** Starting at `7705bdd`, learn a bounded range of views at different sizes and travel directions from isolated, confirmed observations. Keep stable anchors and compare only similar scales. Use learned evidence when a recent segment lacks enough views. Verify memory bounds, continuity across a second loss, review exclusion, reset and ordinary playback. Revert this stage after any dependent stage. No migration is needed.
* **P0.5f · Identity confidence.** Separate clear, pending and disputed decisions. Require sustained agreement against competing cars before using learned evidence to resolve staggered returns. Quarantine new observations after a gap. Crossings, missing evidence, contradictions and unresolved assignments must not strengthen an identity. Keep the established time limits. Test the failed Hong Kong window and both absence controls. A lower split count cannot justify a new takeover. Revert this stage independently to restore the earlier admission policy.
* **P0.9 · Library memory.** Persist selected verified views with owner, Vehicle, body shell revision, camera context, descriptor version, source track and trust provenance. Keep the current Session number local. Across Sessions suggest a match for confirmation. Bound retention, support deletion and invalidate evidence when a shell changes. Verify owner isolation, migration, reopening and rollback to local memory with the reader disabled.
* **P1 · Corrections and examples.** Record human confirmations separately from automatic associations. A corrected link can supply a positive pair. Confirmed distinct cars in the same scene supply difficult negative pairs. An undo must invalidate dependent examples and rebuild affected profiles. Preserve original positions, assignment history and export compatibility. Use local storage by default with explicit control over retained crops.
* **P2 · Dedicated encoder.** Compare a compact model trained on verified RC examples against the existing descriptors. Keep entire Sessions, camera setups and vehicles apart across training and evaluation. Report false merges, splits, switches, missed laps, unknown rejection, processing time and memory. Require independent scenes with similar shells. Keep the current matcher available as fallback.
* **P3 · Controlled model updates.** Version examples, preprocessing, descriptors, weights and evaluations together. Stage candidates separately and compare in replay before activation. Reject regressions, retain a known working version and roll back incompatible features with the model. Never replace weights during a live Run.

Track the [delivery checklist](ProjectChecklist.md). Repeat [the livery controls](#concurrent-livery-verification) and compare the same decoded inputs, saved samples, laps and exports. Measure ordinary and interrupted playback separately. Treat tracker derived references as diagnostic proxies only.

## Development sequence

1. **P0.5a · Identity.** Preserve the existing short association window and twenty second departure rule. Compare a confirmed new track with missing open Stints using first sighting, elapsed time, position, size and accumulated appearance. Require a unique match in both directions. Exclude simultaneous tracks and ambiguous contacts. Single colour requires supporting geometry. Restart the provisional lap clock across a loss while retaining completed laps. Verify returns, fresh arrivals, identical competitors, noise and misleading colour.
2. **P0.5b · Durable links.** Add owner scoped identity records and track boundaries in the existing database. Support libraries from before this change. Store each new association with the same transaction as its admission or resumption. History exposes the links and correction audit without copying samples. Test migration, restart, isolation, Trash and conflicting edits.
3. **P0.6 · Streaming writes.** Use a single bounded position queue per active capture. A writer thread owns its connection. Submit immutable batches approximately every second or at 600 points. Apply backpressure on saturation. Completed laps, identity changes and closure wait for ordered commits. Surface errors and leave the last durable evidence recoverable. Test blocked storage, failed transactions, queue bounds and resource release. Compare memory and throughput with the existing thirty minute simulation.
4. **P0.5c · Dense traffic follow up.** Label competing cars frame by frame at the four unresolved Hong Kong gaps and independent close passes. Record incorrect merges, splits, missed laps and time to reacquire separately. Require fewer splits with no additional incorrect merges and unchanged reference laps. Keep reciprocal evidence and avoid raising timeouts to hide a split.
5. **P0.7 · Historical measurements.** Benchmark indexed queries and archive size at ten hours and multiple car counts. Keep the original input timestamps, sensor provenance, coordinate units and calibration revision. Derived metric positions and telemetry must be reproducible independently. Evaluate a separate file per Session or compressed columnar archives only after testing backup and cross file recovery. Maintain immutable videos as separate files.
6. **P0.5d · Concurrent liveries.** Compare both returning cars at similar apparent sizes. Verify that a missing car cannot donate its number to a rival. See [replay evidence](#concurrent-livery-verification).
7. **P0.8 · Operational checks.** Exercise process death, disk exhaustion, lock contention, camera reconnect and long hardware runs. Track pending batches, write latency, committed sample time, missed frames, distinct entries and false associations. Keep the timing board experimental until these checks and the P1 field exercise pass.

## Implemented contracts

[Attendance](../src/domain/practice.py) assigns temporary track keys. [Practice](../src/live/practice.py) alone decides when a new key needs a new car number. A driver leaving the field, an observation disappearing and a camera losing its clock are three different events.

* Keep the existing short association window of two seconds. After a longer loss, keep the open Stint eligible until twenty seconds since the last sighting. A candidate that appeared before expiry may finish confirmation after expiry. A camera disconnect or a gap in the input clock closes the Stint.
* Compare a return near its last location by size, appearance and the first new position. When the car reappears farther away, check ordered movement, direction and appearance against up to 360 prior observations. In traffic, require recurring body colour for a distant match. A similar rival can block it. Both directions must have one eligible match.
* Normally motion confirmation takes at least one second. Where route evidence could resolve a match, allow up to two seconds from first sighting before issuing a provisional number. A confirmed return resumes the existing Stint with its count and best lap. The new provisional clock replaces the old clock. No lap spans the loss. No positions are synthesized during confirmation.
* A closed Stint stays closed. The existing Session recall rule looks for two prominent hues and compatible size among recent eligible profiles. A plain car returning after departure can still receive another number. A driver can confirm a provisional number or assign the completed Stint to another number in Practice history. Confirmation records an assignment to the same number. Overlapping Stints within a Run cannot share a number.

### Storage contract

The owner catalogue supplies isolation. [Identity records](../src/web/services/practice_identity.py) and [PracticeStore](../src/web/services/practice_store.py) use the same SQLite file as the activity.

* `practice_vehicles.id` identifies a vehicle in this library. `practice_entries.id` identifies its participation in a Session. The pair of Session and number selects the entry. `stints.vehicle` keeps the existing integer. History adds `entry_id`, `vehicle_id`, `tracks`, `review` and `corrections`. A new entry receives a fresh library identity. No automatic sharing across Sessions is enabled.
* `practice_tracks` has a unique key on Stint and start time. The methods are `new`, `recall`, `review`, `resume` and `legacy`. Each interval starts at first sighting and excludes the start of the next interval. The first saved measurement may follow admission. An upgraded library receives one initial boundary per existing Stint and one entry per current Session number. Repeating setup preserves the identifiers.
* Read `positions` by Stint and capture time. They are observed preview boxes in pixels. Fresh catalogues use a composite primary key with `WITHOUT ROWID`. Older tables stay in place. Reassignment updates the Stint and appends to `assignments` in one transaction. Neither samples nor `passages` change. Keep corrected and disputed profiles out of automatic recall.
* [PracticeWriter](../src/web/services/practice_writer.py) owns a single SQLite connection on a worker thread with full synchronization. The capture loop submits immutable batches at about one second of input time or 600 points. At most two submitted batches can be outstanding in addition to the producer buffer. A full queue blocks the producer. Video and catalogue changes still run synchronously.
* A lap commits with any pending samples after earlier batches finish. Admission and resumption wait for the queue and then use their own catalogue transaction. Closure drains the writer. A failed batch rolls back and prevents further commits on that stream. Recovery marks unfinished Stints interrupted. Abrupt exit can lose uncommitted data. The batching interval alone cannot guarantee a maximum loss during slow writes.

### Dense traffic decisions

[Discovery](../src/live/discovery.py) computes two optional colour differences from the same foreground pixels used for the palette. Subtract mean green from mean red and mean blue, then normalize both by the largest channel mean. This preserves weak colour in cars whose bright panels fall into the same white histogram bin. No extra image or feature vector is written to the catalogue.

[Attendance](../src/domain/practice.py) caches the mean of this signal over the existing bounded trail. Beyond the 120 ms motion prediction horizon, a strongly inconsistent colour can reject a candidate inside the search radius. A nearby washed out observation can still match. When a distinctive car has been missing for over two seconds, protect compatible observations from a conflicting established or tentative track.

During return matching, a moving car may reach a section that it has never visited on camera. Another car can supply an example of the lane, travel direction and apparent size. The returning car must supply its own distinctive colour evidence across multiple observations. Check the mean and at least sixty percent of up to twelve recent samples. A similar visible competitor or competing arrival can veto the link. Require reciprocal uniqueness. A return starts a new observation segment in the same Stint with a fresh clock. The two second association window, twenty second absence rule, gate maths and storage schema are unchanged.

Cameras with poor colour separation, identical liveries and different vehicles entering after another leaves remain difficult cases. A shared route cannot identify a driver. Preserve the review action. Require separate evidence for recognition across Sessions.

## Photo scope for named vehicles

[Vehicle metadata](../src/web/services/vehicle_library.py) and [training selection](../src/web/services/reid_feedback.py) share one snapshot. A Session retains access to its own visible labels for the current shell. Only a named Vehicle with cross-session use enabled can supply a label from another Session. Check scope before ranking, decoding and fitting. Current Session numbers, manual assignment, live recall and exports stay independent. Photo pairs remain local to one Session.

The editor sends an explicit choice and checks both the old name and scope when saving an existing car. The owner catalogue keeps the nullable name and shared-photo flag together on `practice_vehicles`. An unnamed car retains its library ID and Session number. A local-only car contributes photos only within the applicable Session. Eligibility still depends on visible Runs, current shell and confirmed attribution. Trash and restore change visibility without deleting photos. Earlier experimental libraries are isolated.

## Body shell revisions

[Shell changes](../src/web/services/vehicle_shells.py) take effect in capture order. Each car starts at revision 1. The owner catalogue installs both shell tables and the admission trigger at creation. The trigger records a Stint generation only after a shell event exists. Each change appends one event for that Vehicle. Each new Stint records the latest event number across the catalogue. Earlier Stints implicitly use zero. A photo or profile is current for a given car only when its Stint was admitted at or after that car’s latest change. Clocks restarting at zero, moving a Stint, restoring a Session or undoing an assignment cannot change the capture event.

The library applies this rule before choosing training photos, forming pairs or reading live profiles. It also checks the suggested target against the original capture event. The [editor](../frontend/src/live/IdentityForm.tsx) sends the displayed revision with edits. A competing change rejects the stale write. Retired Stints keep their original measurements and audit records. A manual correction can still place the Stint with a different car, whose own shell history decides eligibility.

[Regression tests](../tests/test_vehicle_shells.py) cover successive revisions, fresh evidence, exact ownership after restore, stale requests and reopening. In temporary databases, two concurrent processes submitting revision 1 returned one success and one conflict. Alternating changes on two cars kept each car independent after restart. The two [recording controls](ReviewVerification.md#recording-checks) each retired two confirmed test photos and one live profile. Replaying the first nine seconds again yielded seven eligible Stints on A and fourteen on B. Confirming one new Stint restored one example locally and in a second Session with photo use enabled. The same footage simulated both shells. This does not measure field accuracy.

Use the matching client, server and catalogue for rollback. Earlier libraries do not share the current shell journal. See [photo provenance](#photo-provenance) for the capture and label audit.

## Photo provenance

The [capture loop](../src/live/continuous.py) records the input clock only when a crop wins the existing sharpness comparison. [PracticeStore](../src/web/services/practice_store.py) snapshots the bytes and metadata together. The [writer](../src/web/services/practice_writer.py) resolves the latest observation track starting at or before that time within the same Stint. It commits one record in practice_photo_sources alongside the JPEG. A resumed track can win. A later sighting or a later flush cannot change the source. An unknown track leaves the photo without a source record.

Windows inputs use the existing opaque camera ID. Network input records only the word stream. Device names, addresses and file paths are excluded. Each owner has a separate catalogue. The [library](../src/web/services/reid_feedback.py) reads capture records for visible Stints in the selected Session only. Sharing a label with another Session does not expose its source or the original Session number. The directory returns a Stint revision, track count and one-based source segment. Track IDs and the ordered correction journal stay in SQLite. The optional `photo` field is `saved`, `video` or `deleted`. Only saved images support deletion or training. A video candidate can still return 204 if a readable frame is unavailable. Missing and deleted images never request a preview. Directory covers prefer a saved image from the current shell.

The stored descriptor version identifies the photo feature recipe available at capture. Increment PHOTO_DESCRIPTOR_VERSION when changing preprocessing or the descriptor. Training recomputes features from the saved JPEG. Only selected photos that decode and produce a vector show the current training descriptor. The active label points to the original assignment through its feedback rank. Confirming the same number and assigning a new number have different labels. Undo restores the original rank. A missing audit snapshot or an unmatched rank leaves label origin unknown, including older catalogues where numeric keys can coincide by chance.

[Tests](../tests/test_photo_sources.py) exercise a first-track winner, a resumed winner, skipped frames, queued writes, old labels, undo, data-only mode, shared labels, retirement and deletion. The two [recording controls](ReviewVerification.md#recording-checks) produced 11 and 30 identical saved JPEGs compared with `8175a1c`. Each stored time matched an encoding of the winning bytes, and each track matched the recorded boundary. One winning image in B came from a resumed track. All 41 winning timestamps followed the Stint start. Observed boxes, Stints and laps matched both baselines. This isolates the storage change and does not benchmark recognition.

The v4 catalogue installs source tables and invalidation triggers before any capture. The photo and source are written in one batch. Replacing or removing the photo invalidates its provenance. Retention is one saved crop per Stint and up to eight training examples per car across 32 cars. The [optional archive limit](#photo-archive-limit) bounds new saved photos independently of the training window.

## Photo archive limit

The [shared editor](../frontend/src/live/PhotoArchive.tsx) appears before opening a photo or video capture and in the vehicle library. GET and PUT at /api/live/photo-archive return the saved count, configured limit and settings revision. The owner catalogue supplies the scope, including Sessions and Runs in Trash. A video preview, deleted crop or training vector consumes no slot. Unlimited is the default and zero blocks new slots. This is a photo count, not a disk-space guarantee. Original videos remain under the chosen recording policy.

[Settings](../src/web/services/practice_archive.py) are optional. GET returns unlimited capacity when the owner has no saved limit. The first PUT creates one settings row. Edits require a closed camera and the last displayed settings revision. Ordinary photo captures and deletions change the count without invalidating a settings edit. Concurrent edits must reload after a conflict. The editor does not retry a write on its own.

The [writer](../src/web/services/practice_writer.py) checks the limit under the existing write lock. A full archive accepts a better view of an already saved Stint. Otherwise new Stints take available slots in batch order. The same decision filters JPEGs and their source records. The limit never evicts a photo or label. Measurements, laps, video and manual assignment continue. Only a committed skip activates the in-memory notice for the current camera connection. Explicit deletion frees a slot once the total is below the limit.

[API and storage checks](../tests/test_photo_archive.py) cover owner isolation, hidden Runs, stale saves, rollback, restoring unlimited capture, and two queued writers competing for a single slot. The [browser exercise](../frontend/tests/vehicleLibrary.browser.mjs) checks both languages, zero, invalid input, cancellation, a competing save, a live limit of one, deletion and returning to unlimited. The two recording controls saved 3 of 11 photos on A and 0 of 30 on B. Positions, Stints and all recorded laps matched the uncapped controls. The saved JPEGs matched their original bytes. The continuous MP4 files decoded at the first and last frame with 902 and 901 frames respectively on the 30 Hz clip clock.

A local synthetic catalogue with 100,000 entries used the covering primary key index. Across 200 decisions over twelve candidates, the median cost was 1.94 ms at the full 100,000 limit and 0.017 ms at zero. Zero bypasses the count. This measures the decision only, excluding capture, encoding and commits. Physical camera endurance remains unverified.

To roll back the policy, save **Unlimited** with the camera closed. To roll back the feature, revert server and client together. Older writers ignore the limit and can add photos. The settings row can remain in place. Reopening with a current reader counts all retained photos, including those added during a downgrade.

## Saved photo deletion

The [photo panel](../frontend/src/live/VehiclePhoto.tsx) distinguishes a saved crop from a legacy video preview. A confirmed label may be outside the training window or have an unreadable image. Only local Stints whose selected image produced a feature vector appear as currently used. The training status is for the open Session. The [source panel](#photo-provenance) distinguishes the capture clock from the Stint start.

The client sends the selected Stint's assignment count and the current car's shell revision. [Deletion](../src/web/services/vehicle_library.py) shares the identity editing lock and write transaction with assignments. The server verifies owner, Session, visibility, completion and both revisions before deleting one stored JPEG and its feedback. The same transaction adds a Stint key to practice_deleted_photos. A deleted preview returns HTTP 204 before clip access. The library omits the image from covers, training and suggestions. Previous shells remain individually deletable. Label undo requires the original JPEG to exist. Removing a photo does not alter measured positions, live tracking profiles, assignment records, laps, original video or existing backups.

[API regressions](../tests/test_vehicle_photos.py) cover transaction failure, legacy read compatibility, scope, stale edits, deletion with a saved clip, training window refill and undo. The [Chrome exercise](../frontend/tests/vehicleLibrary.browser.mjs) checks the confirmation target, Escape, narrow-screen Chinese labels, undo and reload. Both recording controls removed a previous shell photo and a newly confirmed one after nine seconds of additional playback in temporary libraries. The latter removal reduced that car's example count from one to zero in both Sessions. All original boxes, Stints and laps matched the controls. These tests do not measure recognition accuracy.

Revert client and server together. The deletion table can remain. An older reader at `47d250d` regenerated a preview from a retained video in a downgrade test. Keep a current reader to suppress previews. A code rollback cannot recover a deleted JPEG or its training label.

## Confirmed photo pairs

[Feedback collection](../src/web/services/reid_feedback.py) reuses the classifier's bounded snapshot. A pair needs two visible, closed Stints in the current Session, two active human labels and two decodable training photos. The same car can contribute a pair across Runs. Distinct cars need a shared measured timestamp in one Run. The two saved crops can come from different frames. Each pair of Stint IDs counts once. The library rebuilds the pairs after each change and exposes only totals. A suggestion adds no label. The classifier still fits individual confirmed views. This change stores no new images or weights.

[API checks](../tests/test_vehicle_library.py) cover clock offsets, undo, hidden evidence, invalid photos, reassignment and both training limits. [Recording controls](ReviewVerification.md#recording-checks) used temporary labels for every eligible Stint and compared pairs with independent timestamp intersections. Moving a non-overlapping Stint to a confirmed car added one same-car pair on each recording. Withdrawing that photo reduced the distinct-car count from 43 to 37 on A and 107 to 99 on B. Undo and reopening restored both counts and the positive pair. Positions, boxes and lap records matched the controls. These test labels do not establish recognition accuracy.

The optional SQL query checks its half-second budget every 1,000 SQLite operations. On timeout the library returns null for the counts and continues fitting. A temporary database with 32 Stints of 18,000 positions each and fully staggered clocks previously blocked a concurrent writer past its three-second timeout. In two repeats the writer committed in about 0.55 seconds. Synchronized input produced all 496 pairs. This budget covers only the pair query. Reverting the feature needs no catalogue migration.

## Boundaries and recovery

Keep the current journal mode for this branch. Verify the packaged SQLite runtime and local volume before enabling WAL. An upgrade must include safe backup of a live library and a checkpoint policy. Avoid extra database services and additional desktop dependencies. The video writer remains separate from position transactions.

Compare the same recordings with and without injected observation loss. Record natural playback separately from fault injection. A match by spatial proximity is a diagnostic and cannot establish identity in a pack. Require the existing offline result and export digests, four reference lap counts and stable durable identifiers. A reduction in raw counts alone cannot justify merging cars. Use the [continuous timing verification](ContinuousTiming.md#verification-record) as the earlier reference.

Stop capture, back up the closed library and revert changes in reverse commit order to return to `dd02e5f`. Preserve added tables. Older builds can still read Stints, laps, positions and assignments. Restore a backup on a separate copy if an older build has subsequently changed associations. Never erase the only copy of an observation.

## Verification

The following measurements describe the earlier baseline. See [Dense traffic verification](#dense-traffic-verification) for P0.5c.

Implementation `fee1970`. The full local `python dev.py release` check passed in 181.7 seconds with 342 Python tests, 100 frontend tests, TypeScript, the production build and both Chrome exercises. Browser coverage included four analysis viewports, language switching, automatic admission, reload, assignment and reading the correction back. The desktop OpenAPI document matched the baseline for 57 paths and 35 schemas. Additional response fields in untyped history and board records are checked separately.

Baseline `dd02e5f`. Use temporary catalogues and local copies only. The private recordings, reference files, detector traces and experiment logs stay outside Git. The [practice tests](../tests/test_practice.py) cover the event rules without private media.

### Ordinary playback

Repeat the [automatic replay](ContinuousTiming.md#verification-record) through FFmpeg and the Windows receiver with file input. Preserve capture timestamps. Both builds produced identical ordered digests of car number, time and centre coordinates and the same displayed lap durations.

* 0174 had one Stint, 2171 positions and four laps. The digest prefix was `e3d8458cc781`.
* White had one Stint, 4122 positions and thirteen laps. The digest prefix was `ae5516cf957b`.
* Hong Kong had 10660 positions and nineteen Stints across the field. The digest prefix was `da42f5e4c975`. Green retained number 3 with 10.199 and 11.616 seconds. Red retained number 5 with 12.893 and 10.123 seconds. Other short segments persist. These nineteen records cannot establish the number of physical cars.

The separate offline CPU run reproduced 2362 samples and four laps for 0174, 4266 and thirteen for white, and 1614 and two per reference car for Hong Kong. After normalizing generated source IDs and image URLs, raw tracks, results, CSV and JSON matched the private baseline. Bird view JPEGs matched byte for byte. Run restoration and Session restoration across restart preserved the files.

### Controlled observation loss

Replay the same detector output into Practice at frame index divided by nominal frame rate. Continue advancing the input clock. Keep the loss of observations distinct from a receiver disconnect.

1. For 0174 and white, hide all observations for approximately one lap at seconds 4, 6, 8, 10 and 12. Use 5.3 seconds for 0174 and 10.2 for white. Also hide 2.5, 4, 7, 12 and 15 seconds starting at seconds 16, 18 and 20. Observe four seconds after each gap. Require observations on both sides, a single Stint and a single number. Reject laps spanning the gap.
2. Baseline retained the same Stint and number in zero of forty cases. This build retained both in nineteen of twenty for 0174 and twenty of twenty for white. No lap crossed a gap. The 0174 loss from second 20 to 35 produced a provisional number flagged for review.
3. For Hong Kong, remove observations within 24 preview pixels of just one reference car. Repeat for each car using start and duration pairs in seconds of (5, 2.5), (8, 4), (12, 3) and (14, 5). Compare the most frequent nearest visible number within 16 pixels during three seconds before and five seconds after each gap.
4. The dominant number persisted in zero of eight baseline cases and four of eight here. Green retained it at starts 8 and 12. Red retained it at 12 and 14. The earliest losses for both cars and the red loss at 8 seconds still need investigation. The green loss at 14 seconds yielded a provisional number. Nearby vehicles can enter the mask or the measurement radius. This diagnostic cannot certify actual identity or rule out swaps.

### Failure and resource checks

A separate child terminated after a committed lap and one buffered sample. Two desktop API restarts each found the lap once, marked the Stint interrupted and kept the camera off. The pending sample was lost. A second connection holding a write transaction triggered `SQLITE_BUSY`. Limiting the writer connection to its current page count triggered `SQLITE_FULL` in a temporary database. Each failed batch rolled back. Reopening retained the previous position and lap and passed the SQLite integrity check. Actual loss of power or physical disk capacity remains untested.

At 20 Hz the accelerated two car practice loop wrote 71960 positions and 596 laps over 1800 seconds of input time. The fresh catalogue used 4956160 bytes versus 8044544 previously. Traced Python allocations rose from 321698 bytes at second 100 to 331122 at the end. The old ending value was 94575 bytes. The extra observation history and worker have a memory cost. These measurements exclude native allocations, decoding, discovery, the UI and video recording.

### Storage scale

An accelerated position fixture used ten hours of timestamps at 20 Hz per car and full batches of 600 samples. The test bypassed the periodic checkpoint to isolate table size and indexed reads. Each query materialized one minute for one Stint in timestamp order. SQLite used the composite primary key. All 100 queries per fixture returned 1200 ordered samples and each database passed `quick_check`.

* Two cars produced 1440000 positions in 116076544 bytes. Median query time was 1.02 ms and the 95th percentile was 2.15 ms.
* Six cars produced 4320000 positions in 346443776 bytes. Median query time was 1.01 ms and the 95th percentile was 1.19 ms.

These are local measurements of fresh databases with synthetic boxes, short histories and no videos. Caching and concurrent work affect query timings. Keep SQLite for the next iteration. Measure older libraries, migration, concurrent reads, backup and long histories before choosing another archive. Physical camera operation, sustained capture for a full day, CUDA, macOS and installed desktop upgrades remain outside this check.

## Dense traffic verification

Baseline `565a766`. The first change `431bccd` protects distinctive returning observations and checks lane evidence. The second change `69b95ab` rejects an incompatible car after the local motion prediction expires. To roll back, stop capture and revert these two code changes in reverse order. No data migration is required.

### What failed

Time aligned inspection of Hong Kong frames and track assignments found three failure modes.

* With a loss starting at second 5, the returning green car approached a pale car near frame 450. Numbers 7 and 1 took observations near the green reference. The returning red car lost its detections to number 4 near frame 480. These cars already had numbers before masking.
* The red loss starting at 8 and green loss starting at 14 produced new numbers 12 and 14. The car had insufficient evidence on its own earlier route or the palette reported mostly white. The new approach can use another observed lap path with separate colour evidence.
* In an additional green case starting at 4.5 seconds, the last green position was near (307, 264). After 150 ms the tracker accepted a conflicting vehicle near (442, 292) moving back on the adjacent lane. Number 3 followed that car and recorded a lap across the mask. This persisted through the first change. The prediction guard fixed it. A stricter trial also removed a lap from another car in ordinary playback. Keeping nearby glare eligible preserved that lap.

### Replay protocol and measurements

Use the [original masking procedure](#controlled-observation-loss). Keep the same capture order, detection boxes and palettes for both builds. Pass the additional chroma values only to the new code. Run through the end of the recording. Continue to score the three seconds before and five seconds after each mask. Classify a changed dominant number as an apparent split if it is new or a possible takeover if it had been observed before the mask. Check each original Stint separately for laps spanning the entire mask.

1. The original eight vehicle cases improved from four to eight retained numbers. Add (4, 3), (6, 4), (10, 2.5), (15, 3), (16, 4), (17, 2.5), (4.5, 3.75), (7.5, 3.25), (11, 4.5) and (13, 3.5) in seconds. Mask just one reference car at a time. Across all 28 cases the baseline retained 12 numbers, produced 13 apparent splits and three possible takeovers. The final build retained all 28. Each target had two observation segments. Laps spanning the entire loss fell from one to zero. Affected numbers recorded 22 laps in total across the 28 replays. Missing passages still invalidate laps.
2. The median delay to the first observed original number nearest the reference within 12 pixels was 1.00 second. The range was 0.57 to 2.12 seconds. A different number was nearest within that radius on 166 frames across the 28 recovery windows. Neighbouring vehicles and the confirmation delay affect this count. Dominant number agreement cannot prove every observation was assigned correctly.
3. Mask both reference cars simultaneously for each of the four original windows. Score each car separately. Retention improved from four of eight to seven of eight. Possible takeovers fell from two to zero. One split remains. With both hidden from second 8 to 12, a similar competitor still conflicted with the red car at second 14. The system assigned number 13 for review. Inspect competing track 46 and its history before changing the veto.
4. As a negative control, keep each reference hidden for ten seconds from 4.5, 5, 8, 12 and 14 seconds while others drive. One baseline identity kept following another vehicle through the end of the mask. In the final build none of the ten original numbers received a position later than 0.12 seconds after masking began. The spatial mask can leave edge fragments visible.

The windows overlap and come from one recording. Some informed the implementation. Only the two reference trajectories are labelled throughout. Review more independent camera angles and similarly painted vehicles before generalizing these findings.

### Compatibility

The targeted practice suite passed 25 tests, including five [traffic checks](../tests/test_practice.py). The final `python dev.py release` run at `69b95ab` passed 347 Python tests, 100 frontend tests, TypeScript, the production build and both Chrome exercises in 180.5 seconds. Browser coverage included four analysis viewports, preview, language switching, automatic admission, reload and vehicle assignment.

The full Windows receiver replay with FFmpeg file input reproduced the three [ordinary playback](#ordinary-playback) digests, displayed laps and Stint counts. Hong Kong still yielded nineteen Stints in the field. The single car exercises stayed at 39 of 40. The separate CPU exercise again matched raw tracks, results and exports after normalizing source IDs and image URLs, identical JPEG bytes, Trash restoration and a reopened Session. Real camera endurance, physical timing accuracy, CUDA and macOS remain unverified.

## Concurrent livery verification

P0.5d starts at `62efe0c`. Commits `c78c696` and `9337c49` affect live practice within an open Stint. They use the existing sparse observation trail. Neither the detector nor the offline ReID engine changes. The two second association window, twenty second departure rule, database and lap clock stay intact.

### Decision rule

[Attendance](../src/domain/practice.py) first collects possible returns and competing arrivals as before. Consider a pair only when exactly two arrivals have the same two possible histories and neither history has another claimant. Both arrivals must be confirmed, observed at the same capture time and separated from both histories by more than two seconds. Each pair must have at least five sightings within 50 ms of each other with centres more than two apparent body diagonals apart. This excludes sequential fragments and nearby duplicate boxes.

Compare only views between 70 percent and the reciprocal of 70 percent of each arrival's median box diagonal. Require at least seven usable samples for each of the three profiles in each comparison. A profile contains the median of each chroma channel, dominant hue coverage and white coverage. The closest profile must be within 0.20 in Euclidean distance and beat its rival by at least 0.15. At least two thirds of the individual views must also favour it by more than 0.05. These are empirical thresholds.

Both arrivals must independently choose distinct histories. Observed lane direction and sustained colour must support each choice. Uncertain tracks, competing moving cars with the same dominant paint and conflicting tones can veto a pair. The original review path handles unresolved cases. If only one car comes back, a missing rival of the same hue can still block the match even after it temporarily loses lane support. This last guard prevents a false association seen at 13.517 seconds.

### Replay results

Use the [traffic protocol](#dense-traffic-verification) with the same chroma values in both builds. Compare the dominant number within 16 preview pixels over the three seconds before each gap and five seconds after it. Run to the end to check laps. All windows below come from one recording and some overlap.

1. Mask both Hong Kong reference cars across the original four windows. Seven of eight retained numbers became eight. Across all fourteen windows, retention rose from 26 of 28 to 27 of 28. No original number timed a lap across the entire gap. The nearest number within 12 pixels differed from the original on 346 frames across recovery windows, down from 521. These counts include nearby traffic and confirmation delays.
2. In the gap from second 8 to 12, frame inspection showed two distinct red cars. Temporary track 46 had a larger white roof area. Track 51 showed more red paint. At second 13 they resumed numbers 1 and 5 respectively. Number 5 recovered a subsequent 10.123 second lap. Two centres over 35 pixels from the offline red reference at frames 895 and 1502 matched the ordinary live detections at the edge of the image.
3. One reference split remains when both reference cars disappear from second 10 to 12.5. The other red car reappears as track 45 at second 11.5 after a shorter gap. It receives number 12 without a review flag before track 54 confirms. Track 54 gets number 13 with review requested. Investigate both assignments. Do not silently rewrite admitted identities.
4. Hiding one reference at a time retained 28 of 28. The ten absence controls and 39 of 40 single car outcomes matched the earlier logs. The 0174 gap starting at second 20 for 15 seconds still produced a provisional number.

### Similar paint controls

Replay ordinary detections through Attendance at 60 Hz. Use current positions of temporary tracks 1 and 7 as proxies for the two red cars only when observed. Suppress detections within 24 pixels of either proxy during the following windows, given as start and duration in seconds. After the gap, score the nearest observed number within 12 pixels for five seconds. Skip close passes within 35 pixels. These proxies are derived from the tracker and cannot replace independent labels.

* Both original numbers resumed in windows (8, 4), (10, 3) and (16, 4). Neither resumed in (6, 3), (12, 4) or (14, 3). The baseline recovered neither number in any of the six windows.
* Repeat each window twice while continuing to suppress one car through the end. In twelve trials the remaining car took the missing number once on the baseline and never with the final guard. Only three trials recovered the correct original number. All nine remaining dominant numbers had the review flag in saved history. This protects against a false merge at the cost of unresolved splits.

The [regression tests](../tests/test_practice.py) cover detection order, scale, glare, mixed evidence, simultaneous sightings, a third competitor, stale tracks, a missing rival and both persisted Stint boundaries. Acquire a second labelled scene before tuning thresholds. Audit all nineteen natural Stints separately.

### Cost and compatibility

At `9337c49`, the 32 practice tests passed. The complete `python dev.py release` check passed in 214.4 seconds with 359 Python tests, 100 frontend tests, TypeScript, a production build and both Chrome exercises. Browser checks included four viewports, automatic admission, preview, saving, reload and assignment.

Five timed passes after warmup used the 1614 recorded Hong Kong frames, an in memory sink and no video decoding. Median total time for ordinary playback was 642 ms before and 557 ms after. For the gap from second 8 to 12 it was 795 ms and 565 ms. The 99th percentile per frame was 0.90 and 0.97 ms in ordinary playback, 3.42 and 0.96 ms with the gap. Background load varied and the matcher can stop searching sooner on success. These measurements cannot establish a general speedup. Two additional masked passes with Python allocation tracing peaked at 725484 and 690606 bytes for the respective builds. Live traced bytes after collection stayed constant between passes in each build. This excludes native camera and database memory.

The Windows receiver with FFmpeg file input reproduced the three original detection traces byte for byte. Saved position digests, Stint counts and displayed times matched [ordinary playback](#ordinary-playback). Separate CPU checks compared 2362, 4266 and two sets of 1614 samples, lap results, CSV, JSON and image exports, Trash restoration and reopening. Hardware camera endurance, CUDA and macOS remain unverified.

To roll back, stop capture and revert `9337c49` followed by `c78c696`. No storage migration is required. Existing recorded assignments remain intact.

### Short returns and close passes

On 22 December 2026 the coordinator compared `39c9fa6` with the [short return rules](../src/domain/practice.py). [Synthetic tests](../tests/test_practice.py) reproduced an immediate takeover just eight pixels from a rival's stale prediction. They also cover a merged box followed by one or both colours, a distant lane, weak colour history, opposite detection order, a missing partner and manual selection. After a joint loss longer than one second and at most two seconds, two similar cars need independent livery and route matches on three fresh samples. A single strong match cannot identify the other car. Confirmation preserves the original Stints and completed laps. A new passage starts the clock again.

#### Hong Kong reconstruction

Decode source frames 1571 through 3184 of the [Hong Kong race](https://www.youtube.com/watch?v=twyn-rsIvxg&t=26s) at 60 Hz, scaled to 1280 × 720. Number those 1614 frames from zero. Run Discovery with polygon `(0,440) (45,400) (49,366) (110,287) (167,267) (540,202) (785,171) (909,157) (1279,261) (1279,372) (1000,541) (715,719) (0,719)` and time crossings from (680,453) to (850,623). The earlier local extract and exact polygon were unavailable. This reconstruction uses a fresh decode and different temporary keys.

* **Visible close pass.** Frame 576 shows green above red and white. At 582 a single 24 × 9 box covers both. At 583 the baseline gives the first red box to green. By 585 both numbers have exchanged places. After the fix, at 690 red and white is still 1 near (820,510), green is 3 near (674,525) and orange-red is 5 near (648,205). Ordinary playback changed from 20 Stints and 7 provisional laps to 19 and 8. The extra lap has no independent timing reference.
* **Masked replay.** Freeze observed centres from two baseline Attendance passes. Use temporary track 8 from the polygon above for orange-red and track 1 from a second pass for red and white. For that pass replace the three vertices after (1279,261) with (1279,381), (1085,535), (712,719). Use the six short windows above, a fresh Practice store per run, 24 px masks and the same 12 px scoring radius and 35 px separation. Compare the dominant observed ID over the preceding three seconds with the following five. The centres are tracker proxies. Only the cited visual checks are manual.
* **Full traffic.** Both versions recovered both numbers in 0 of 6 windows. At second 5, number 5 now waits 1.65 s instead of returning immediately. In the twelve trials keeping one target masked, the remaining car had its original dominant ID twice. At frame 480, masking the orange-red car still lets a smaller reddish patch near (336,278) take 5. At 600 the displaced box is on a dark car near (449,286). This remains unresolved.
* **Isolated control.** Keeping only detections within 12 px of either reference raised joint recoveries from 0 to 2 of 6. The windows starting at 12 and 16 seconds took 1.683 and 1.167 seconds respectively after the mask ended. At second 5 the isolated orange-red car now splits. The full scene includes a red barrier tip near (204,313) at frames 805 and 952 and a spectator near (1160,437) at 806. Both produced competing tracks. Do not infer a general success rate from filtered replays.

#### Other recordings

Replaying the [two local excerpts](ProjectChecklist.md#fast-returns-after-short-simultaneous-losses) through LiveSession preserved every observed box, 451 sampled board states, Stints, laps and saved photos. A had 901 inputs, 11 Stints and 16 laps. B had 1800 inputs, 30 Stints and no laps. Moving an entry, undoing and reopening preserved lap ownership. The short masks still returned A's 4 and 5 at frame 604 and B's 14 and 17 at 722. A's green pair split after longer masks of 45 and 52 frames starting at 360. B's 14 lacked a reference after the longer masks. Neither recording establishes general accuracy for similar paint.

To roll back, stop capture and revert the short return and close pass commit. No migration or rewrite of saved assignments is needed.

### A marshal's pole beside car 5

The [reconstructed Hong Kong clip](#hong-kong-reconstruction) shows a marshal reaching across the track to turn over a stopped dark car. At local frame 469 the orange car is at (222,286) and the smaller red tip of the pole at (242,270). Both are visible again at 479 near (304,269) and (328,277). At 493 the shaft crosses the rail. At 511 the tip approaches the dark car and at 557 it touches that car. These are manual checks against the source image. The tracker proxy for 5 itself follows the pole at 470–475, so agreement with that proxy alone would reward the mistake.

Against `2e20d6a`, keeping the other observations from the last matched frame lets the tracker reject a smaller, darker neighbour outside the predicted body. This applies before both automatic and manually selected timing. No images are retained by this check.

* Ordinary Hong Kong playback changed only six observed positions. The pole no longer reports as 5 on frames 470–475. The car returns at 478. All 19 Stints and eight provisional laps match.
* With the two 24 px masks from 480 through 584, incorrect observations of 5 fell from 37 to zero during the gap. In the next 300 frames, 229 observations under the displaced number disappeared. The red and white car resumes 1. The orange car remains a separate Stint marked for review, displayed as 12 in this run. Do not treat abstention as an identity recovery.
* [Regression tests](../tests/test_practice.py) reproduce an extra lap in automatic and selected timing, including a stationary tip that starts moving later, slower motion and missing detections. The checks preserve real returns, simultaneous sightings and a shrinking car on its predicted path. Both A and B retained all 2701 input frames' observed positions, 451 sampled board states, Stints and laps during full replay.

A moving tool can still produce an independent track. Stop capture and revert the neighbour check commit to restore previous behaviour. Existing timing records and assignments are unchanged.

### Motion before timing

From `f8cc780`, new tracks must show travel beyond their initial and current size, with a measured point away from both endpoints. A wide turn needs two such samples if they both lie outside the direct travel range. The tracker retains up to 180 distinct consecutive centres until confirmation, then clears them. Using only the appearance samples missed cars that crossed and stopped within 75 ms. The rule does not affect already confirmed cars. An oversized first detection can still delay admission of a slow car beyond the three-second provisional window.

A fresh decode of the [Hong Kong extract](#hong-kong-reconstruction) reproduced all 1614 frames and 12931 detections including appearance measurements. Replay the same observations and masks through a fresh Practice store per trial. The following counts use the dominant number in the five seconds after each mask. A delayed or provisional number counts as a miss if the original number never becomes dominant.

| Condition | Before | After |
| --- | ---: | ---: |
| Both original numbers in full traffic | 0/6 | 1/6 |
| Only one car returns with its original number | 3/12 | 7/12 |
| Returning car takes the absent car's number as its dominant ID | 0/12 | 0/12 |
| Both original numbers with other traffic removed | 2/6 | 2/6 |

* The successful joint mask covers frames 960–1049. Both numbers first matched again at 1120, 1.167 seconds after reappearance. The orange car was near (529,241) and the red and white car near (656,203), beside green. Source checks at 1160–1161 and 1220 also show the two red cars on different parts of the course. The mask beginning at 480 still leaves the orange car under provisional number 12 for review.
* Ordinary playback removed two false Stints. The old 11 followed the barrier tip and 14 followed motion at the spectator boundary. Match the 17 remaining Stints by their start times because later numbers shift. All eight recorded passages and durations agree. Four boxes at 814 and 816–818 now follow the white car passing the barrier. Three more positions on the dark car at 1143, 1144 and 1146 agree with its visible path under the red rail. Total observed positions fell from 10182 to 10038.
* Direct A and B playback retained the same positions, board snapshots, Stints and laps. All four additional masked replays per recording retained their positions and histories. [Tests](../tests/test_practice.py) cover static jumps, shrinking boxes, outliers, slow travel, turns and stopping immediately after crossing. The synthetic and repeated camera tests do not establish accuracy at new venues.

To roll back, stop capture and revert the initial motion check. Existing results require no migration.

### Research and diagnosis of a staggered return

The first joint investigation by [tracking_researcher and systems_optimizer](../AGENTS.md#project-agents) used `179ef4e` and the [Hong Kong reconstruction](#hong-kong-reconstruction). Both roles used the same question. Does the detector miss the orange car after the mask, or does the timing system lose a valid match while waiting for its rival?

* [OC-SORT](https://arxiv.org/abs/2203.14360) uses observations to reduce the drift of motion estimates during occlusion. Its [implementation](https://github.com/noahcao/OC_SORT) is useful for a motion comparison. A reconstructed path cannot establish a measured finish crossing.
* [Deep SORT](https://arxiv.org/abs/1703.07402) associates detections with stored appearance features. Its [reference implementation](https://github.com/nwojke/deep_sort) uses a pedestrian model. The cached observations have boxes, colour and brightness measurements but no learned embeddings. Test the existing trusted appearance history before changing the model. Neither external tracker was installed or benchmarked in this experiment.

Keep the detector input fixed. Mask both cars at frames 480–584 and trace the last observation, first return, confirmation, first public identity and saved Stint separately. The orange track last seen at 479 returns at 585, a gap of 106 frames. Red and white returns at 592 after 121 frames. These gaps straddle the 120-frame motion window. Red and white resumes 1 at 652. At 653 the orange track has a visible rival and a matching appearance history. The old rule still checks the 106-frame gap and never sees the prediction expire. The driver gets provisional 12 at 705.

The optimizer varied only the time used to test prediction expiry. The control retained the original first-sighting bounds, rival check, independent appearance votes and evidence of travel on a previously observed lane. In a second experiment, requiring the identical car to have traversed that lane prevented recovery. This distinction matters on an early lap. Compare wrong assignments and absent-car controls before accepting a higher recovery count.

#### Measured outcome

The [return rule](../src/domain/practice.py) keeps the original gap bounds at first sighting. Once one rival has resumed and both cars are observed apart, it checks prediction expiry at the latest measurement. Two trusted histories, consistent appearance, lane support, no conflicting rival and three fresh samples are still required. [Tests](../tests/test_practice.py) include reversed input order, a missing gallery, a tie, an additional rival and a one-second initial gap. Selection remains manual in selected-only timing.

In the 480–584 mask, the initial vote at 653 was interrupted. Observations at 655, 660 and 665 restored 5 at 665, 1.333 seconds after the first return. The new observation track starts at 585. The board does not backfill observed positions during confirmation. At 665 the source shows orange near (714,226). At 666 the red and white car is near the chequered line beside green. At 1500 orange crosses the configured gate near (757,530). These spot checks supplement the tracker proxies.

* In five seconds the orange reference went from 159 matches to provisional 12 and 119 misses to 199 matches to 5 and 79 misses. Across six simultaneous masks in traffic, joint recoveries rose from 1 to 2. The other 34 ordinary and masked cases across Hong Kong, A and B retained their observed positions and histories. All 18 additional Hong Kong controls using three- and four-second masks also matched.
* Extending this mask experiment through frame 1613 reduced 19 Stints to 18. All five passage times and durations stayed identical. The 10.120 s lap at 25 s now belongs to the original Stint starting at frame 65. Reopening, reassignment and undo preserved its tracks and laps. Full A and B video playback retained all 451 sampled board states.
* This experiment tests association after a controlled detection loss. A similar third car can still be misleading. A separate nearby-position path can accept a candidate with weak appearance evidence. Stop capture and revert the staggered return change to restore the former decision. Existing assignments are not rewritten.

#### Nearby returns beside a resumed rival

Baseline `98ad3c7` allowed two shortcuts. A box at x=580 could update the old track ending at x=590 before a candidate existed. A separate candidate could also take the same number through a single position match. Both paths now check for a same-colour rival that appeared after the loss and has resumed an earlier Stint or is under review. An unrelated new arrival and a brief loss of at most one second retain the previous behavior.

In the [regressions](../tests/test_practice.py), clear two-car evidence at 10 Hz restored the old number on the third fresh vote, 1.2 s after reappearance for both 1.7 s and 2.1 s gaps. Tied evidence and missing galleries could not inherit it. Missing the rival on the first vote delayed a successful return by one sample. A sustained loss led to review, excluded from automatic recall until confirmed. A third same-colour car can require manual review even with a strong two-car match. In the three-car control the short gap produced a separate provisional number at 1 s and the longer gap at 2 s.

* Full A and B playback through LiveSession matched all 901 and 1,800 frames of observed positions, 451 sampled board states, saved Stints, laps and review flags. These checks cover unchanged behavior on those inputs.
* Of 53 fixed-detection replays, 52 matched the baseline frame by frame, including recovery of 5 at frame 665. In the [Hong Kong reconstruction](#hong-kong-reconstruction), mask both targets at 360–539 and keep red and white masked through 839. Baseline 1 followed temporary track 54 for all 114 frames from 726 through 839. At 726 the source shows two distinct cars at (77,604) and (216,433), and at 810 at (512,327) and (242,327). The tracked centres stayed at least 82 px apart. These are two visual checks with tracker references between them.
* The original Stint now ends its observations at frame 359. The separate candidate from 666 appears as provisional 13 at 786 with review enabled. Completed laps, times and owners did not change. This avoided a false match. The joint recovery count remains 2/6.

Stop capture and revert the nearby-return change to roll back. No stored identity or historical assignment is migrated.

#### Last return among three similar liveries

At `2321eb3` the last car always needed manual review with two same-colour rivals present. The new path requires one missing identity, at least one rival that resumed during the loss, both rivals observed now and repeated separate sightings of each pair. All three trusted galleries need seven comparable views each. The gap bounds, route support, competing-claim checks and three fresh votes still apply. More than three same-colour histories are outside this rule.

[Body and paint comparisons](../src/domain/livery.py) now share a median ranking and per-view vote. Each supporting view must beat **all** opponents at once. For example, with paint proportions 0.2, 0.5 and 0.8, a mixture of two low, five middle and two high observations separately gives the middle car seven votes against each rival. Only five of nine win both comparisons. The track stays in review.

[Practice regressions](../tests/test_practice.py) restored the original Stint after 1.2 s of observations in both the 1.7 s and 2.1 s synthetic gaps. A tie, a similar third car, missing colour history or disappearance of a rival led to review at 2 s. Prior laps stayed on the original Stint. All 53 fixed-detection controls on A, B and Hong Kong matched the baseline. None of the four remaining Hong Kong joint misses had this three-car configuration. The positive evidence is synthetic. Stop capture and revert this change to restore mandatory review for this case.

#### A final paired vote

At `1c6b9ae` two pairs in the [Hong Kong reconstruction](#hong-kong-reconstruction) reached the two-second admission deadline with two votes per car. Both cars received provisional numbers just before the next appearance sample.

[Live practice](../src/live/practice.py) now waits up to 120 ms from the **earlier** deadline for a reciprocal pair. Both cars must still be visible, with two distinct samples each by the deadline supporting different identities. The third vote remains mandatory for each car. A missing partner, disputed evidence or a late sample invalidates the claim before either Stint can resume. The existing 150 ms first-sighting tolerance includes nine frames at 60 Hz. Selected-only timing bypasses this path.

Measurements during the extra wait go through the final owner's clock once, in order. Stopping before a decision saves them under review. [Practice tests](../tests/test_practice.py) cover an actual crossing during the wait, a lost vote, a missing pair and a frame jump past the deadline. Independent synthetic checks recovered both cars at all ten arrival offsets from zero to nine frames. Interrupted pairs stayed in review and all eight measured laps survived.

* With the same 53 cached inputs, only the two full-traffic masks below and the isolated second mask changed. Both original numbers dominated after 4 of 6 joint masks, up from 2. Single-return controls stayed at 7 of 12. The count uses tracker proxies. Manual checks covered 11 source frames across the four earlier misses, both recovery frames and the finish at frame 1500. There are no continuous independent labels.
* Mask frames 720–809 or 840–944 inclusive. The board withheld both numbers for five additional frames (83 ms), then restored 1 and 5 at frames 935 and 1070 respectively. At frame 1613 both runs had 17 Stints instead of 19. All six and five lap timestamps and durations respectively matched after reopening. In the first run a 10.120 s lap moved from provisional 14 to 5.
* Drop the orange detection at 932 or 1067, or skip seven frames immediately after the deadline. None of these four controls resumed either number. All kept 19 Stints and the original passage times. Unmasked source replays A and B matched across 451 board samples, saved boxes, laps, Stints and reopened results.
* The masks starting at 300 and 600 still fail. The first lacks comparable red-and-white views at the returning scale. In the second, route support is weak and another track competes. Test these separately with independent labels before changing admission rules.

Stop capture and revert this change to restore the two-second cutoff. No storage migration or weight change is required.

#### A short return on an unseen segment

From `622f261`, suppress the two [Hong Kong](#hong-kong-reconstruction) targets at frames 600–689. The prior orange track never reached its return lane. At the three deciding samples the nearest distance between its latest twelve views and its old path was at least 113 px. A separate detection moved up to 25.35 px within its initial 32.25 px diagonal. The source at frames 723, 774 and 793 shows a spectator beside the track there. Changing only the lane check or only the competing detection did not restore either car.

For a simultaneous short return, at least one car must follow its own route. The other may use a segment entirely outside its history only if two trusted, separately observed cars traversed it in the same direction. Its recent track and its isolated gallery must each win the livery comparison. Nearby conflicting evidence still vetoes the match. Only an unconfirmed, certain patch with a full second of weak colour and complete movement history inside the initial diagonal can be excluded from short-pair competition. A third moving car still blocks the pair.

* [Regression tests](../tests/test_practice.py) cover two recoveries and nine negative controls. Across 53 fixed-detection replays, only the full-traffic 600 mask changed. Both original numbers returned together at 793. The source shows red and white near (485,407) and orange near (971,191). The two single-return controls and selected-only playback stayed unchanged.
* At 1613 the reopened history had 18 Stints instead of 20. All four lap timestamps and durations matched. The 10.120 s lap at 1500 moved from provisional 13 to 5. Four frames near the reference for 1 at 1278–1281 still have another number, as in the baseline. These checks use tracking references and selected source frames.
* Joint recovery reached 5/6. The mask at 300 still needs review. Red and white had only five trusted views, all at least 46 px across. The query median was about 22 px. Nearby cars blocked isolated sampling on the far side. A different query scale cannot supply seven trusted views. The single-return result remains 7/12.

Stop capture and revert this change to require both prior paths again. Saved history is unchanged by rollback.

#### A second car reaches the same exit

At frame 1558 of B, car 17 left the straight. The prediction extended about 117 pixels beyond its last measured centre. When 23 was hidden until the same exit, its first visible box was within 41 pixels of that centre. The ordinary match cost exceeded 1.5, but the white share in 17's history was only 44%. The [clock check](../src/domain/practice.py) now also rejects that weak neutral match when the measured distance is less than the predicted travel. The existing speed, timing, review and colour conditions still apply. A real return close to the exit can be missed. The earlier genuine return of 17 at 826 moved 158 pixels against 44 predicted and still succeeds.

Compared with `13e314c`, the [101 windows](#a-pale-car-disappears-before-the-straight) retained 29 returns and 2,068 matching positions. Seven windows lost the 27 incorrect observations of 17 and two of them also lost 32 later false observations. All seven now match the unmasked recording for every other car through 1798. In a raw replay with reversed detection order, withholding 23 at 1503–1592 left 17 last seen at 1558 and 23 at 1502. Reopened SQLite contained 30 Stints and zero laps. Both stayed under review. Both unmodified recordings in both modes, 95 controls, 26 early exits and 16 late returns were unchanged.

An additional sweep used starts 1463, 1479, 1494, 1506, 1518, 1530, 1542, 1554, 1566 and 1578 and released 23 on every frame from 1584 through 1597. Across 140 trials, 17 stopped taking all 255 positions of 23 and all observed cars matched the reference from 1598 onward. The 1479 start exposes an earlier swap when a moving car passes a stopped one. In those trials 30 positions previously returned to the right number only after two switches. The other nine starts retained all 90 correct positions.

The remaining ten positions labelled 26 in five of the original windows belong to a new Stint awaiting review. Assigning that segment to 23 and undoing the assignment after reopening preserved its tracks and laps. Revert this change to restore the previous match rule. Saved observations require no migration.

#### When a stopped car looks like a return

An experimental rule required two earlier cars to have followed the same route at a compatible interval and the candidate to remain still for two observations. It reconnected the five split segments in B. A negative control kept 23 absent and inserted a stationary lookalike for ten frames, using each of 13 actual observations of 24 from frames 1534–1546. With releases at 1458, 1465 and 1472, the experiment assigned the substitute to 23 in 25 of 39 trials. These are synthetic counterexamples, not a field error rate. The rule was rejected. Keep the segment available for manual assignment and undo.

#### A pale car disappears before the straight

In [recording B](ReviewVerification.md#recording-checks), an automatic clock for 23 could follow a small dark patch at 1423, a reflection outside the lane at 1443–1444 or the bright end of another car at 1520–1522. The last patch moved beside a smaller coloured patch. The two joined at 1523 while 23 remained visible farther down the bend. The bright end alone scored better than some correct returns.

The [matcher](../src/domain/practice.py) checks ordinary returns after the 120 ms prediction expires. For an automatic clock under review, the last detection and the history must both be neutral and the smoothed white fraction must exceed 25% for this check to apply. A detection with a full palette needs at least 25% white. A smaller patch with chroma magnitude at least 0.25 inside the existing split radius also disqualifies the match. This leaves both detections available to other tracks. Manual timing, the fast exit check and independent route confirmation retain their own rules. A genuine car next to a coloured rival can still be missed.

**Replay against `fa4a622`.** Remove only the detected boxes of 23 in each [test window](#a-fast-white-car-leaves-the-frame). For the second sweep, shift the first start to 1399, keep the seven-frame stride and use lengths 65 through 105 in steps of ten. Keep the same upper bound on the exclusive end. Compare measured boxes through frame 1597 and check for later attachments through the last cached frame, 1798.

| Windows | Matching returns | Off-reference returns | No return after change | Matching positions |
| --- | ---: | ---: | ---: | ---: |
| Original 101 | 10 → 29 | 79 → 0 | 72 | 834 → 2,068 |
| Shifted 84 | 7 → 21 | 67 → 0 | 63 | 562 → 1,466 |

All previous matching positions survived. The original sweep reversed detection order on the candidate. Of its 29 recoveries, 27 occurred immediately and the other two took two and eight frames. Neither sweep attached a measurement to 23 after 1597. Other measured identities changed in eight original and six shifted windows, where all of their boxes and IDs returned to the unmasked reference. The windows overlap and share the same source. Agreement with an unmasked replay cannot establish real-world accuracy.

**End to end.** On raw B, drop the observations of 23 from 1468 through 1527 and reverse detection order. After reopening SQLite, the last position before the gap was at 1467. All 70 remaining positions from 1528 through 1597 belonged to 23. Review stayed on, no laps appeared and the other 29 cars matched. Unmodified A and B in automatic and manual modes and 95 cached controls matched their previous outputs byte for byte. The [regression test](../tests/test_practice.py) covers time, colour, proximity, detection order and clock ownership.

**Open problem.** In 12 of the original windows, 17 and 26 still took 27 and 10 positions respectively from the end of 23's path at frames 1593–1597. These assignments also occurred on the baseline. Revert the matcher change to restore the previous behaviour. Stored positions are unaffected by rollback.

#### Shared neutral colour checks

Appearance and motion matching now use [`neutral_tone`](../src/domain/livery.py). A measured chroma magnitude below 0.075 counts as neutral, including zero. Missing colour supplies no evidence. The fast return supported by two other traversals keeps its inclusive limit of 0.075. [Regression tests](../tests/test_practice.py) cover missing and zero chroma, the exact limit and a value just above it.

Against `eb10f18`, both original recordings in automatic and manual modes and all 95 cached replay summaries matched byte for byte. Reopening the temporary databases preserved the positions and review flags. To roll back, revert the appearance and motion changes together. No migration is required.

#### A fast white car leaves the frame

In [recording B](ReviewVerification.md#recording-checks) on `cfb31f9`, white 23 left the lower straight at frame 1597. The next accepted box at 1683 was a six-pixel-wide sliver on a different lane. Following that box through 1707 reveals red bodywork, with two separate white cars nearby. SQLite attributed 18 positions from 1683–1700 to 23. There is no reliable evidence identifying either later white car as the original 23.

The [matcher](../src/domain/practice.py) now rejects a weak ordinary match (cost above 1.5) for an automatically timed car under review when all of the following apply.

* The last sighting is more than 120 ms old. At the old speed, the 120 ms prediction moves the centre more than twice the last box diagonal.
* White makes up more than half of the smoothed colour signature. Both the historical colour and the new detection have chroma magnitude below 0.075.

This leaves the detection available to competitors. It preserves the independent route check and the existing one-second weak-match rule for manual clocks. A real high-speed return with weak evidence can still be missed. The [boundary tests](../tests/test_practice.py) cover the prediction horizon, speed, colour, cost, short histories, timing and review status.

**Why these checks matter.** Using the last frame's brightness failed when only frame 1597 was removed. A fixed second radius around the last measurement broke five earlier recoveries of the twin lights in 13 exit trials. Applying the weak-match threshold to all automatic clocks changed 1,258 frames in B. A broader rule for white cars lost three correct returns before the straight.

**Reproduction.** Withhold the last zero through twelve observed boxes of 23 ending at 1597. With five missing frames the old clock took a small fragment of 24 at 1607 and then followed 24. All 13 trials now leave 23 unobserved after its last real box and preserve every other car. Repeating the exercise for 17 at 745 preserves the original seven recoveries and six misses. These are controlled changes to the detections, not edits to the video.

**Verification.** Raw A retained its 11 Stints and 16 laps. Raw B retained 30 Stints and zero laps. After reopening, 23 had 198 positions instead of 216, was still marked for review and was last seen at 1597. Its old box showed as unobserved through 1716 and left the board at 1717. The other 29 cars matched, including all 28 positions of 30 through the final decoded frame. Manual clicks on both recordings were unchanged. So were assignment and undo for 17, 23, 26 and 30. Of 95 cached controls, 94 were identical. In full B and 55 additional masked replays, only 23 changed relative to the corresponding control. A reversed raw replay masking 17 through 1276 retained the recovery at 1284.

**Remaining risk.** In a separate test, remove only 23's observed boxes starting at 1398 through 1537 in steps of seven frames. Try lengths 60 through 110 in steps of ten, keeping only windows whose exclusive end is at most 1597. Score through 1597 against the original positions. Before and after this change, ten of 101 windows recovered 834 matching positions in total. Another 79 windows contained 2,880 positions off the reference. The original replay is a consistency check and cannot label every car in a crowd.

To roll back, stop capture and revert this matcher change. No database migration or historical reassignment is involved.

#### Clicking just before a merge

On `986d24b`, both orange and white were selectable at 1052 in [recording B](ReviewVerification.md#recording-checks). The next three frames had a single box assigned to orange. A click on white expired before its separate box appeared at 1056.

[CarChoices](../src/live/practice.py) invalidates the public token immediately when the box disappears. An accepted click can wait privately for up to 120 ms from the last measurement, only while one and the same larger confirmed track covers the old centre. Recovery requires the original unambiguous track, motion of at least one original box diagonal in the direction of travel and exactly one matching body among all detections. Closing capture, losing coverage or failing any check discards the click. No clock or sample starts for the hidden car until separation.

In a raw replay with white, orange and pink clicked together at 1052, SQLite held 155, 185 and 214 measurements respectively after reopening. The white sequence matched the earlier click at 1051 from 1056 onward. Orange retained the three shared boxes, which cannot localize either car separately. Earlier clicks in A and B were unchanged. Nine cached click patterns matched in three detection orders. Another 72 replays combined four masks including the original, two lengths of missing observations, three click sequences and three orders. The stopped car kept its earlier selection, a click at 1481 expired and a fresh click after separation worked. These were capture service checks. A visible expiry notice remains open.

Stop capture and revert this change to restore next-frame expiry. No saved data changes.

#### Keeping a click with its car

On `0941a90`, clicking orange at frame 900 in [recording B](ReviewVerification.md#recording-checks) saved 246 positions. Of these, 218 matched the twin lights after the contact at 931. The lights were unavailable for a separate click at 1151. At 1316 a white car and a pink car claimed different fragments of the same tail.

Selected timing now frees the oldest expired track only when an isolated arrival needs space, all 24 slots are occupied and none is provisional. After a shared loss, a small unselected neutral track can compete for a bright detection through ordinary scoring. It still needs a fresh click. After one second without a measurement, a selected clock rejects ordinary matches costing more than 1.5. This can reject a real but weak return. The independent route check and two-second selection deadline still apply.

We replayed both original videos through the capture service, clicked preview tokens and read every saved position after reopening SQLite. In A, selecting 4 and 5 at 120 reproduced 582 and 594 observations and three laps. In B, five selections yielded the following results.

| Click | Result |
| --- | --- |
| Orange at 900 | All 329 measurements matched automatic 20. None matched 17. |
| White at 1051 | 156 measurements through 1213. Neither the merged box at 1053 nor the pink light at 1316 was saved. |
| Pink at 1052 | All 214 measurements matched automatic 21. |
| Twin lights at 1151 | All 326 measurements matched 17, including the return at 1233. |
| Stopped white at 1480 | 113 measurements through 1597. The later weak return at 1683 was rejected, avoiding an eventual switch to 30. Automatic 23 still takes 18 measurements at 1683–1700. |

The references measure consistency, not independently labelled accuracy. A click on white one frame later at 1052 still expired during the merge. Automatic timing matched both raw controls and 95 cached replays. A reversed masked replay, 47 mask endpoints and eight extra gaps retained their previous outcomes. Stop capture and revert the domain and live changes together to restore the old selection policy. Saved positions are unaffected by rollback.

#### Late return with a known approach

On `9d7af08`, masking the twin lights in [recording B](ReviewVerification.md#recording-checks) from frame 1230 through 1274, 1275 or 1276 cost automatic car 17 all 322 measured positions after the bend. Compared with the unmasked run, the masks themselves removed 42, 43 or 44 of those positions. An earlier pass provided a second opportunity. At 1283 and 1284, both boxes matched the same view at 886, with body errors of 0.145 and 0.147. The direction cosine against 881–886 was 0.902. Those two observations arrived 2.119 and 2.135 seconds after the last sighting.

For a car already timed automatically, the [hidden bend](#twin-lights-after-the-hidden-bend) check can finish up to 150 ms after the two-second deadline. Both unclaimed observations must uniquely match a common historical sample. Their motion must agree with the approach to that sample (cosine at least 0.8, historical samples at most 150 ms apart). Only the second observation restarts measurement. Ordinary matching, historical gap limits and driver selections retain the original deadline. The [tests](../tests/test_practice.py) cover competing cars, two boxes, different templates, a broken approach, reverse motion and selection expiry.

All nine combinations of mask endpoint and detection order recovered at 1284. The reopened database contained 271 additional measured positions on the same Stint, with its review flag intact. No other car changed. The 51 differences from the original consisted of the masked positions plus nine, eight or seven visible positions before confirmation. The clock reset across the gap. Stopping on the first sighting wrote no position for it. Reassigning and undoing 17, 23, 26 and 30 preserved their saved histories.

Both raw recordings and 95 cached controls were unchanged. A reverse-order raw B replay with 47 detections removed reproduced the 51 differences. The 44 shorter masks retained their results, and eight extra gaps during the later pass caused no transfers. Extending the mask through 1282 still allowed recovery. At 1283–1287 there was no longer a qualifying pair before the deadline, so 17 stayed lost. The unmasked replay measures consistency. Physical identity still needs independent labels. Revert the domain and live changes together to restore the previous route deadline. No database migration is needed.

#### Two arrivals before expiry

On `ebec39b`, masking 17 through 1274, 1275 or 1276 in B left two isolated detections competing for the last slot at 1476. The larger one began a track. The car later numbered 26 had to wait until 1477, when an older track expired. Its first published observation at 1596 was missing. Treating every track within 120 ms of expiry as free changed the unmasked run.

The [same reserve](#a-full-field-at-the-exit) now also covers a second arrival if a new track already took a slot this frame and a confirmed track will reach its 20-second deadline within one capture interval. Use the previous interval only if it is at most 120 ms. A match or a rejected fragment cannot count as an arrival. Automatic timing must still have a provisional clock after expired tracks are removed. A faster next frame can delay expiry, but the extra track never forces eviction or permits a 26th track.

The masked field rose to 25 at 1476, returned to 24 at 1477 and reused the reserve at 1652. In each of nine replays (three mask endpoints and three detection orders), all 29 other cars matched the unmasked positions, clocks and saved summaries. The raw reverse-order replay differed only on 17, missing 322 measured positions. No observations were added to bridge the gap. Reverting this change restores the previous arrival timing while retaining the prior exit rule.

#### A full field at the exit

On `dd0005f`, the three [long masks](#passing-a-stopped-car) in B left a confirmed but unassigned track last seen at 1558. At 1652 it still had 0.43 seconds to return directly. All 24 slots were occupied. The new box at (0, 228) could not start a track. At 1711 car 23 began taking observations of another white car. The last 27 of its 88 changed frames matched car 30 in the unmasked replay. Discarding stale candidates or allowing an extra slot for any missing candidate also changed the unmasked recording.

After matching, automatic timing can admit one extra isolated detection if an unresolved car disappeared near an earlier car's last position. The older car must have disappeared more than two seconds before the candidate began. Both tracks must be confirmed and unambiguous, and the candidate must have been missing for more than one second and at most two. The location check only affects capacity. It cannot assign an identity or start a lap. The [capacity tests](../tests/test_practice.py) cover the 25-track ceiling, same-frame returns, provisional clocks, uncertain matches and time boundaries. Selected-only timing supplies no pending clocks.

All three masks, each in original, reversed and shuffled detection order, produced 30 Stints instead of 29. Cars 23 and 30 matched the unmasked replay throughout. This establishes agreement with the control. The original white car's identity after 1597 is still unverified. Car 17 remained lost and 26 appeared one frame late at 1596. The pending track and clock stay in memory under the usual expiry rules. Stopping while that candidate is missing does not create a training sample.

Both original MP4 inputs, 95 cached controls and 44 shorter masks matched their previous results. In a raw B replay with 47 detections removed and the remaining detections reversed, the saved results agreed with the cached test. Eight additional gaps after the pass produced no transfers. Moving, undoing and reopening 17, 23, 26 and 30 preserved their histories. Revert the capacity change after capture to restore the 24-track limit. No migration is needed.

#### Passing a stopped car

In B on `dfa5ccc`, hiding 17 from 1230 through 1274, 1275 or 1276 left an unconfirmed car approaching a stationary white car. Both contours had area 129 at 1481 and merged into one of area 259 at 1482. The new track had six detections and only two samples in its trail. It could not pass the longer history check. White 23 took the combined box and followed the moving car for 77 frames including the merge. Clicking white in selected-only timing reproduced the error even on the original recording.

The [stationary pass tests](../tests/test_practice.py) cover the shorter approach. Four recent samples must put the stopped car within two pixels of its last centre. The incoming car must close the gap by most of its travel. The combined contour must contain the stationary centre and agree with the sum of the separate foreground areas within 15%. The existing shared-box rule can then maintain motion without confirming the newcomer or recording the merged centre. If the moving car emerges first, a brief dispute still cannot move the stationary clock.

In all three masks, 23 had no position updates at 1482–1485, resumed at 1486, and took zero of the 77 observations. Hiding white for another one to eight frames also gave zero transfers. In 48 manual replays, an earlier selection stayed with white. Clicking at 1481 expired without creating a Run or Stint. A fresh token after separation worked, including with four extra missing frames. SQLite positions matched the observed boxes after reopening. Reassignment and undo passed. These were service tests. The camera still lacks a notice when a pending click expires.

The three longest masks still lost 17 and produced 29 Stints. The unassigned passing car occupied a slot at 1652, preventing a new arrival from starting there. Relative to the unmasked run, 26 missed one frame at 1596, 23 acquired another car at 1711, and 30 was absent. The original white car's identity after its later exit is unverified. Revert this matcher change after stopping capture to restore the old overlap handling. No stored position is rewritten.

#### Split beside the pink tail

On `e612e51` the [hidden bend](#twin-lights-after-the-hidden-bend) failed when the returning car was masked from 1230 through 1262–1265. At 1272 and 1273, measurements were close to the previous pass at 866. Both body errors (0.134 and 0.126) were within 0.17. Both box diagonals (67% and 69% of the old diagonal) failed the 70% scale check. At 1482 car 23 took over the missing car's path for 77 frames. Later numbers 26–30 also changed.

Only beside a smaller, clearly separated coloured car, a shorter box can now match if its short side and the square root of its measured foreground area both agree with the earlier scale. This keeps the original distance, body and timing checks. A provisional neighbour already matched to its own distinct box releases its unused alternative. A confirmed or unresolved claim still blocks that alternative. The [split test](../tests/test_practice.py) also checks a field with free slots, where the neighbour can acquire a track of its own.

All four masks restored 17 at 1273. The other 29 cars and saved summaries matched the unmasked run. The 32 earlier endpoints were unchanged. Extending the sweep through 1276 gave 44 recoveries in 47 cases. The last three left fewer than two usable views. Removing the neighbour or contour measurements also prevented recovery. In those cases 23 still followed the wrong car.

Both raw recordings, 53 fixed and 42 shifted controls matched the baseline. A reversed raw B run omitting the detections at 1230–1265 changed only 17 at 1233–1272. Reopening, moving and undoing 17, 23, 26 and 30 passed. Six manual click patterns with and without the mask were unchanged. Clicking the stationary white car at 1481 still recorded the passing car. Revert the two domain changes together after stopping capture. Saved records need no migration.

#### Twin lights after the hidden bend

On `97a0448`, automatic car 17 in [recording B](ReviewVerification.md#recording-checks) left at frame 1156. Its last box was a small fragment. The motion estimate admitted a pink tail at 1209. At 1233 it was still following the tail at (178, 376, 36, 10) while the twin lights were visible at (11, 306, 11, 16). The number switched back at 1260.

An earlier pass left near the same point at 745 and returned with two bright neutral views at 826 and 831. For a dark, low-saturation car with this history, compare unclaimed views with the previous pass within 250 ms of the same elapsed time. Reuse the local scale, route and body checks. Two consecutive, unambiguous views must show movement within the prediction horizon. The first view cannot advance the clock. An empty window leaves the track missing. This uses the bounded trail and one pending observation per car. There is no learned weight or database change.

With the [return checks](../tests/test_practice.py), 17 stayed unobserved through 1232, eliminating 24 early observations. It followed the twin lights for all 28 frames from 1233 through 1260. The only differences in the full replay were 17's positions at 1209–1259. Original, reversed and shuffled B detections agreed. Both raw recordings retained their Stints and laps (A 11/16, B 30/0). The other 52 fixed and 42 shifted controls matched, including all 171 lap events. Moving 17, 20 and 21, undoing and reopening retained the original assignments.

For a longer gap, omit only the returning car's detections from 1230 through each inclusive endpoint from 1230 to 1265. Use the unmasked twin-light boxes as the reference, including the approach near (16, 300) at 1230–1232. Leave competing detections intact. In 32 of 36 runs, 17 resumed on its own path and the other cars kept their observations. With an endpoint of 1260 it resumed at 1262, even if 1232 was left visible. With endpoints 1262–1265 it missed the next merge. In all four cases 23 followed its path from 1482 and later numbers changed. The baseline followed the wrong car earlier but avoided this later switch. These are repeatability checks on one bend, not an accuracy estimate.

Selected-only timing uses a different track history. Six click patterns were unchanged in an in-memory replay. Selecting the twin lights at 1151 still loses them after 1156. Selecting orange at 900 follows the twin lights from 931. At 1316 two selected tracks can report separate lights on the same car. Stop capture and revert this change to restore the previous matcher. Existing records stay intact.

#### Stable detection order

On `cd41a80`, reversing each frame in [recording B](ReviewVerification.md#recording-checks) changed 30 Stints to 29. At frame 9 the same boxes received different temporary keys. At 797 only one of 24 slots was free. Reversal admitted a fragment of area 35.5 instead of a car of area 127.5. The visible box sets first differed at 826. Reversing 797 alone did not change the final count. Later admissions also competed. Restoring just frame 1292 in the reversed run put the total back at 30, without restoring all original identities.

Discovery now retains contour area and breaks ties before the 12-car limit. Attendance applies the same priority before assigning indices, resolving equal scores, suppressing duplicate fragments or creating tracks. Observations without contours use box area. A box includes background and is not interchangeable with the measured foreground. No caller list, saved data or selection token is rewritten.

On both raw recordings the original, reversed and seeded shuffled detections produced identical boards and saved results. A kept 11 Stints and 16 laps. B kept 30 Stints and zero laps. Rebuilding the three detection caches preserved every box and appearance sample. All 53 reversed replays and 42 shuffled shifted windows matched the prior normal order, including 171 lap events. Manual selection was checked separately using an in-memory store. See [order tests](../tests/test_practice.py). Revert the detector and matcher together after stopping capture to restore the previous priority.

The dark car with twin lights in B still took the pink-tailed car's position at 1209 and switched back at 1260 in this baseline. Stable numbering alone cannot establish physical identity.

#### Orange and white separate in recording B

Replay [recording B](ReviewVerification.md#recording-checks) against `2286802` from frame zero. At 1052, automatic number 20 is on the orange car. One box covers orange and white at 1053–1055. At 1056 their centres are almost equally far from the prediction. Orange scores 0.049 and white 0.922, where lower is better. The protection for a missing car of similar colour discarded orange because its score was positive. The remaining box sent 20 after white.

Keep the existing strong history, paint and hue checks. A very close match can proceed within 50 ms as before. Otherwise a score below 0.1 needs two matching samples among the last four, each within 400 ms, and a gap within the 120 ms prediction horizon. A single mixed sample cannot authorise the move. [Deep SORT §2.2](https://arxiv.org/pdf/1703.07402#page=2) and its [reference gallery](https://github.com/nwojke/deep_sort/blob/master/deep_sort/nn_matching.py) motivated checking earlier views. The colour votes and thresholds are local. There is no new model or storage.

If only a smaller neutral box emerges, a strongly painted car can stay unobserved. A dark car with a weak motion match also rejects a distant, abruptly brighter neutral box. Without this second check the white car took another number at 1154 or near 1210. The tracker was already holding 24 tracks at the split. This change does not issue white a new number.

* **Two raw recordings.** A retained all 901 frames of positions, 11 Stints and 16 laps. B retained 30 Stints and zero laps over 1800 frames. Across 451 sampled boards only 20 changed. Its ten extra observations before the merge were retained. From 1056 through 1238 it had 182 observations instead of 155, missing 1213. The saved end moved from 1213 to 1238. Source checks include 1056, 1090, 1156, 1200 and 1235. These are spot checks, not complete ground truth.
* **Controls.** Under both detection orders 20 followed the same boxes. All other observations and Stints matched each order's baseline. Reversing order still changes the total from 30 to 29. Reassignment to a new identity, undo and reopening preserved the tracks and laps of 17, 20 and 21. The other 52 fixed replays and 42 shifted replays matched exactly. All 171 lap events in the fixed set were preserved.
* **Missing orange.** In each order remove only the returning orange boxes for 1–6 or 158 frames starting at 1056. With 1–5 missing frames, 20 recovered on the first available frame. At 6 and 158 it did not recover in the measured window through 1238. None of the 14 trials gave 20 the baseline white boxes.

The correction applies to automatic timing. Manual selection has a different set of confirmed tracks. Orange still lacked a choice at 1052. A separate possible switch involving the dark car around 1260 needs source labels. Stop capture and revert this association change to restore the previous behaviour. Existing saved Stints are unchanged.

#### A dark car and a light blue car share a box

Replay the [Hong Kong reconstruction](#hong-kong-reconstruction) from frame zero against `d27b079`. There are eight laps in both runs. Comparing only totals hides the error. The old run credited a dark car's start at 103.38 to a light blue finish at 762.82. The new run removes that 10.991 s lap and recovers the pink and white car's 9.706 s lap from 82.17 to 664.53. The yellow and white car retains its 10.102 s lap from 957.82 to 1563.94. These are interpolated frame numbers, with no independent transponder times.

| Frame | Source check and replay |
| ---: | --- |
| 166 | Dark 4 near (89,458) and a provisional light blue car near (88,474) have separate boxes. |
| 167–193 | One box covers both. The old scorer favoured the confirmed car by 0.34 to 0.83 at 167. Hold 4 unobserved and withhold the new number. |
| 194, 200 | Separate boxes return. At 200, dark 4 is near (353,454) and light blue 8 near (342,484). Neither inherits a clock across the gap. |
| 242–262 | Two boxes at 242. At 255 both tiny dark fragments belong to 4. Keep 8 unobserved until 257. At 260 the centres are (495,299) and (519,299). |
| 280–310 | At 280 dark 4 stops near (459,296) while blue 8 continues near (432,295). At 302 yellow and white retains 7 near (416,301). Pink and white 2 is missing briefly and reappears on its own lane at 304, reaching (511,243) at 310. |
| 763 | Only 8 crosses the line and starts a new clock. No lap is credited to 4. |

**Association.** Require two previously separate tracks observed together, different confirmation states, an enlarged box whose dark fraction favours the provisional car, and no credible second box. Continue only while the same two predictions compete and the appearance check still holds. The shared centre guides motion without adding hits, confirming a car, updating its appearance or advancing its provisional clock. A small dark fragment cannot restart a pale car beyond the prediction horizon. Separating motion from appearance updates was informed by [Deep OC-SORT §3.3](https://arxiv.org/pdf/2302.11813#page=2). These thresholds are local.

An initial fix broke the yellow car at 964. A stale track with similar paint blocked a precise continuation as the car approached the camera and became more saturated. To keep the observation, require a strong history, a gap of at most 50 ms, a negative same-paint score, over 25% paint coverage and agreement after adjusting for saturation. Short histories admitted unrelated fragments in recording B.

**Checks.** Across 53 fixed replays, 34 copies of the incorrect lap were replaced by 34 pink and white laps. All other endpoints and durations matched. The 36 full-traffic mask cases and 42 shifted cases retained their red-and-white and orange recovery outcomes and first matching frames. Reversing detection order preserved all eight lap times but still changed numbering and the Stint count from 16 to 17. On the two [raw recordings](ReviewVerification.md#recording-checks), A matched and B gained ten source-checked observations of orange 20 at 1026, 1036, 1038 and 1046–1052. Three of 451 sampled boards reflected those observations. All 41 Stints, 16 laps, saved photos, labels and reopened histories matched. The [next change](#orange-and-white-separate-in-recording-b) addresses the switch at 1056.

A manual selection at 125 stayed on dark 4. A request at 166 expired at the merge without selecting blue. Both vehicles could be assigned to separate new identities, undone and reopened. Assigning overlapping Stints to the same vehicle was rejected. Stop capture and revert the shared-box change to restore the earlier behaviour. No saved identities, schema or model weights need conversion.

#### Gantry crossings before confirmation

At `7bbffd2`, replay the [Hong Kong reconstruction](#hong-kong-reconstruction) from frame zero. The numbers here are assigned by Discovery in a new run. Existing recordings retain their numbers. A reviewer labelled the approach from the source before comparing tracker output.

| Car | Crossing frame | First published number after the fix | First measured lap before → after |
| --- | ---: | ---: | --- |
| Pink and white | 82.17 | 2 | No complete lap in the unmasked run |
| White | 89.44 | 1 | 10.667 → 10.546 s |
| Red and white | 99.09 | 5 | 10.064 → 9.903 s |
| Dark | 103.38 | 4 | Reject the apparent 10.991 s lap. The car at 762.82 is light blue. |
| Orange | 116.67 | 6 | 12.935 s unchanged |

At 84 the gantry leaves a 17 × 14 fragment of pink and white. The front at 85 falls 41 px from the prediction, outside its 27 px gate. A second split at 92 lets the old track take white. At 101 white's old track takes the red and white nose. By 105 white is near (454,642) and red and white near (647,571). All of this happens before the driver sees a number. Saving the correct crossing requires keeping the same physical car through the fragments. Changing the displayed number alone cannot repair the clock.

* On an unconfirmed track only, use the median of three recent box diagonals for up to 50 ms after a shrink below 70%. Check forward direction, approach speed, size and paint or chroma. The [OC-SORT direction check](https://github.com/noahcao/OC_SORT/blob/master/trackers/ocsort_tracker/association.py#L240-L259) motivated the direction experiment. The local rule leaves the ordinary appearance checks and the clock's interpolation limit in place.
* Correcting the early history made two similar cars harder to separate. For a long-gap claim against two cars lost within 150 ms, require agreement from the recent tracks, the confirmed gallery and body markings. The current body view must also support the winner so a late switch cannot ride on earlier votes. Reject competing claims, conflicting tones and missing route support. This extends the separated gallery comparison below to two missing cars before either has resumed.
* For short paired returns, a weak recent margin can only be resolved by a full isolated-gallery win with agreeing body evidence. The recent median and latest view must distinguish the same winner, including a fresh comparison against the gallery. Keep the joint three-vote requirement. No model weights or stored assignments changed.

**Replay against `7bbffd2`.** Freeze the original centre proxies and masks. Compare the dominant number before and after the gap within each run. In the 300 mask, red and white and orange appear as 5 and 6 at 299, only 6 at 490, then both at 510, 540 and 580. In the six short masks the first frames with both original numbers were 496, 680, 793, 911, 1070 and 1120. The 480 pair took 15 frames longer and the 720 pair 24 frames less.

| Hong Kong full traffic | Both returned | Only one returned |
| --- | ---: | ---: |
| Six fixed short windows | 6/6 → 6/6 | 7/12 → 7/12 |
| Six 3–4 s windows | 2/6 → 5/6 | 3/12 → 11/12 |
| Fourteen shifted windows below | 7/14 → 8/14 | 8/28 → 9/28 |

These overlapping development cases measure continuity on tracker proxies. They do not estimate general ReID accuracy. The 720–959 double absence still splits both cars. Across 53 cached runs, all 168 earlier lap endpoints remain. The three 300 variants also record a pink and white pass at 664.53. The source supports the colour at both ends, without independent timing. In ordinary playback, 2 can still drift to yellow and white around 302. The dark and blue cars merge at 167 and the later false lap persists. Exclude that lap from timing claims.

Both [original recordings](ReviewVerification.md#recording-checks) matched on all 451 sampled boards, 41 Stints, 16 laps, photos and reopened history. All ten cached A/B runs matched. Stop capture and revert the gantry change to restore the previous association rules. No database migration is required.

#### A staggered return with few isolated views

At `aa74066`, mask both cars on frames 300–389 of the [Hong Kong reconstruction](#hong-kong-reconstruction). The orange car resumed 5 at 489. Red and white returned at 390 and received provisional 9 at 510. Its five isolated samples were all too large for the return. Counting every neighboring box as safe still failed the paint error check. A prototype using the entire old trail also used observations before motion confirmation. At 89 the box follows a white car by the gantry and at 101 it follows red and white. Keep those early views out of the gallery.

**Independent checks.** A separate reviewer estimated centres from the source before consulting the tracking output. Compare only observed board positions within 12 px. A dash means neither target had a published position at its labelled centre. Treat the orange car at 290 and 405 and red and white at 580 as close passes.

| Frame | Red and white | Orange | Published IDs before → after |
| ---: | --- | --- | --- |
| 290 | 226,295 | 445,281 | 1 and 5 → 1 and 5 |
| 299 | 285,277 | 422,283 | 1 and 5 → 1 and 5 |
| 390 | 989,315 | 397,290 | — → — |
| 405 | 1067,284 | 333,307 | — → — |
| 430 | 989,237 | 208,344 | — → — |
| 460 | 847,232 | 164,307 | — → — |
| 490 | 667,217 | 407,249 | Only 5 → Only 5 |
| 510 | 662,198 | 550,249 | 9 and 5 → 1 and 5 |
| 540 | 809,194 | 691,344 | 9 and 5 → 1 and 5 |
| 580 | 909,190 | 1012,298 | 9 and 5 → 1 and 5 |

At 390 the white and black car near (946,317), yellow and white car near (372,307) and stationary black car near (456,294) retained 2, 8 and 6. These checks establish the two target identities at selected points. The rest of the comparison uses tracking proxies.

**Evidence and decision.** [Deep SORT, equation 3](https://arxiv.org/pdf/1703.07402) and its [nearest-neighbor implementation](https://github.com/nwojke/deep_sort/blob/master/deep_sort/nn_matching.py) motivated testing a bounded gallery. The [local matcher](../src/domain/livery.py) uses existing paint measurements and the median of seven nearest views. No network weights changed.

* Keep the original isolated gallery. Before the first resume, also retain confirmed moving views when every nearby detection has a chroma distance above 0.10 and a box gap of at least 15% of the smaller diagonal. Both galleries use the same anchor, sampling cadence and cap of 12 views per size and direction. Freeze the second gallery permanently on resume.
* Only consider the second gallery when one of two rivals has resumed and is still visible, the missing car has never resumed and isolated evidence at this scale is insufficient. Both cars need three isolated anchors and seven comparable supplementary views. The nearest seven and the full supplementary gallery must favor the same car by at least 0.15. Comparable isolated views can veto the choice. The newest sample must also win, even if its size changed. Keep the three distinct votes, lane support and conflict checks.
* At 490 the supplementary galleries held 14 and 8 comparable views. Samples from 486, 491 and 496 supported the return. The first vote counted at 490 after 5 resumed. Stopping at 495 kept a separate review segment. At 496 the same Stint resumed 1 with a fresh clock. Removing the visible rival at 491–529 kept the segment in review. Reversing detection order preserved the result. Manual selection never transferred. Reassigning the whole Stint, undoing and reopening preserved its two tracks and lap. The UI cannot split a single automatic join.

**Regression.** Decoding the 1,614 source frames again reproduced all 12,931 detections. Through 1613, Stints fell from 19 to 18. All five lap times matched. The 12.105 s lap moved from 9 to 1. The 10.120 s lap stayed with 5. Of 53 cached cases only the full-traffic 300 pair changed, preserving all 168 lap times. Both original IDs now dominate in six of six fixed short masks. Single returns remain at seven of twelve. The two [raw recordings](ReviewVerification.md#recording-checks) retained every observed box, 451 sampled boards, Stints and laps.

For sensitivity, hold the first visible frame at 390 and start the mask at 287, 295, 299, 301, 305 or 310. Then fix the start at 300 and restore visibility at 382, 386, 389, 391, 394, 401, 417 or 431. Score through 630. Seven of these fourteen joint variants recovered both cars, up from zero. All 28 single-return variants matched baseline. These overlapping development windows do not estimate general accuracy.

Stop capture and revert this change to restore the isolated-only decision. No catalogue migration is needed. Existing saved assignments remain unchanged.


#### Two pale cars near a stale prediction

At `69b2f07` the two green-and-white cars in [recording A](https://www.youtube.com/watch?v=4wj4kQbuIjo&t=70s) have different dominant hue bins, each covering less than 10% of the sampled body. After a joint loss of 45 frames starting at 530, the trailing yellow-green car inherited 4 at 575. The leading mint-white car became 8 at 605. The same takeover occurred with only the trailing car returning. Source checks included frames 525, 529, 575, 582 and 621. At 621 the two cars were near (178,329) and (120,433). A separate check at 290, 335, 342, 371 and 378 confirmed their running order in an earlier window.

[Attendance and reassociation](../src/domain/practice.py) now protect two separately seen, marked cars with weak paint and at least 30 samples each after simultaneous losses over one and up to two seconds. A car under manual review cannot trigger the new prediction guard for another car. Remember the missing identities before motion confirmation so the first recovery cannot let a late candidate inherit a stale position. Independent matches still require three distinct votes. With a common lighting shift, both cars must be ready together. Insufficient evidence produces a separate Stint for review. [Tests](../tests/test_practice.py) exercise both sides of the time boundary, asymmetric votes, lost markings, delayed arrivals and persistence.

**Repeatable comparison.** Use A at 30000/1001 fps. Freeze the observed centres of 4 and 5 from ordinary playback, supplement the missing 5 at 608 with (317.5,573) from the source, then remove detections within 24 px of each target for 45 or 52 frames. Start at 170, 255, 290, 300, 310, 360, 420, 490, 530, 540 and 585. Restore both or keep one masked. Except at 290, 300, 310 and 540, also delay each return separately by four frames. Score through 730, excluding hidden or missing references and pairs closer than 35 px. Use the dominant observed ID within 12 px for recovery. Count every assignment to the opposite number separately. Reopen each history after 899 for paired returns or 730 for single returns.

| Masked replay | Original numbers before | Original numbers after |
| --- | ---: | ---: |
| Both together | 0/22 | 18/22 |
| Four frames apart | 0/28 | 25/28 |
| Only one returns | 5/44 | 20/44 |

* Across these overlapping trials, cross-assignments fell from 2,471 to zero car-frames. Frames with a reference but no observed number rose from 3,496 to 6,494. Correct simultaneous returns first appeared together 36–57 frames after the mask ended, median 36 (1.20 s). These are tracker-based measurements with selected visual checks. The counts do not establish accuracy on unseen recordings.
* Both 530 masks restored 4 and 5 at 621. The two 290 masks restored both at 371 and 378. The 8.088 s and 7.757 s laps moved from 8 and 4 to 4 and 5 respectively. All 1,150 lap timestamps and durations across repeated trials matched.
* Three previously correct solo returns of 4 now require review, at 255 + 52, 290 + 45 and 530 + 45. In the first two the 8.088 s lap is on provisional 8. Check these before changing the vote margin. With only one car masked from the outset at 530, three of four cases still split without a review flag.
* Of the previous 53 controls only three changed, all in A. Both short 360 masks recovered the pair. With the 90-frame mask at 300, 4 and 5 resumed together at 429 instead of 426 and 450. Both original recordings matched across 451 board samples, boxes, laps, Stints, saved media checks and reopened histories. Selection still required explicit consent in the independent synthetic probes.

Stop capture and revert this change to restore the earlier handling of short pale losses. No schema, model or label migration is needed.

#### One pale car returns

At `af7580a` a whole-track appearance average could hide the differences between cars 4 and 5. A single arrival after a shared loss can now fall back to comparisons at the same part of the track when the average is inconclusive. If just one car disappeared, a separate rival must be visible with the car before and after the gap. A global match to that rival vetoes recovery. A small box with conflicting tint can no longer seize a stale track after a second.

* Pick the nearest comparable box by location for each car, including visible rivals. Compare only samples covered by every history. Require nine of the last fifteen samples, a clear median winner, two-thirds agreement, six distinct supporting historical observations and a winning latest sample. The recorded direction and three distinct votes still have to agree. A missing route can trigger review without delaying admission.
* Keep confirmed positions in the existing final-vote buffer. Save them once under the resolved owner, or as a separate Stint for review on interruption. In five early stops, including 530 + 52 with 4 hidden until 582 and capture stopped at 640, the returning segment survived reopening. Manual assignment and undo preserved lap times. Explicit selection still required a new choice.

Repeat the [previous masks](#two-pale-cars-near-a-stale-prediction) and add 44 trials hiding just one car for the same intervals. For a separate check, repeat both single-return scenarios at 108, 124, 149, 278, 296, 313, 326, 517, 541 and 561 through frame 715. Freeze the masks before comparison. These are overlapping windows in recording A with tracker-based references and visual checks at 30 anchor frames.

| Recovery scenario | Baseline | Local comparison |
| --- | ---: | ---: |
| Both together | 18/22 | 19/22 |
| Four frames apart | 25/28 | 25/28 |
| Both lost, one returns | 20/44 | 32/44 |
| Only one hidden | 5/44 | 31/44 |
| Additional windows, both lost and one returns | 17/40 | 30/40 |
| Additional windows, only one hidden | 0/40 | 24/40 |

* Car 4 returned at 343, 395 and 614 for the three regressions. In the first two, the 8.088 s lap moved back from provisional 8. All four single masks at 530 recovered. In the 44 single masks the median extra wait for a number was 10.5 frames (0.35 s), maximum 30 frames. All 13 unresolved cases were flagged.
* No scored 4/5 swaps occurred. All 1,806 lap times in the first 138 trials and 882 in the additional 80 matched. In the latter group, 11 laps moved from 8 back to 4 or 5. All 53 previous controls and both raw recordings matched, including 451 board snapshots and reopened results. These checks do not measure general accuracy on new footage.

Stop capture and revert the local matching and buffering change to restore the previous behavior. No data migration or weight changes are required.

#### Returns awaiting identification

Baseline `70fbd5c`. During automatic timing, a moving car can remain outside the board while appearance votes are pending. At the end of each frame, count only visible tracks with confirmed motion, a reliable position and a provisional clock awaiting admission. Publish the count and the board together. The optional `identifying` field carries a positive count. It cannot introduce a number, preview label, selectable token or timing row. The camera and timing board share one bilingual status indicator. **Check identity** still means a numbered Stint needs review.

The count clears on missed detections, camera obstruction, disconnect, capture failure and stop. Frames older than one second and selected-only timing cannot show it. The status poll runs 200 ms after each successful response, so a short wait can pass between polls.

On shutdown, release held observations first. For any other visible return still waiting, save the sampled trajectory and its last observed box under an independent Stint for review. Do not advance the provisional clock twice or bridge a gap. During whole-camera obstruction the engine retains the last usable frame. The display clears and no synthetic position is recorded.

* In A, hide car 4 for 52 frames from 530. Six cars kept their times while one awaited identification at 612–641. At 642 the count cleared and 4 resumed. Hiding both cars in that interval produced two pending cars at 612 and neither at 621. In the 290 + 45 single mask of 5, the count gave way to a review flag on 8 at 395.
* Five cached detection replays covered 5,278 frames. The count agreed with the visible confirmed tracks outside the admitted roster. Both raw recordings retained all 451 sampled board states and reopened results. In 53 controls all frame-by-frame board comparisons and the previous 168 laps matched. In 14 Hong Kong cutoffs, stopping during confirmation preserved 20 additional zero-lap Stints for review across repeated windows. The other 39 histories matched exactly.
* Thirteen shutdown probes included stopping before motion confirmation, during a missed detection, after recovery or review, and between samples. At 7.53 s a disputed car retained the final box beyond its 7.5 s sample. Reopening and closing twice did not duplicate Stints. See [practice](../tests/test_practice.py), [status](../tests/test_timing_health.py) and [browser checks](../frontend/tests/timingBoard.browser.mjs).

To roll back, stop capture and revert the change. Earlier clients ignore the optional count and can read the saved Stints. No schema change is needed.

## Live learning verification

P0.5e and P0.5f implement the first two steps in the [learning plan](#continuous-learning-plan). Baseline `7705bdd` uses the same detector and observation representation. Both changes operate within an open Stint. No images, trained weights, new identifiers or gallery records are stored on disk.

### What the gallery learns

At `e1119bb`, the [live service](../src/live/practice.py) retains [appearance memory](../src/domain/livery.py) when the active track changes. A sample must be confirmed, measured, moving and clear of neighbouring detections. Disputed Stints do not teach the gallery. At most one view enters per sparse trail timestamp. Three size ranges separated at 20 and 36 preview pixels and four travel directions each hold twelve observations. Travel direction approximates viewpoint. Each bucket preserves its first sample and rejects large palette or chroma changes. Total capacity is 144 views per open Stint.

The recent track remains the primary source for the existing pair resolver. When one side lacks enough comparable views, compare both galleries at the requested scale. Keep the existing margin, vote and lane requirements. A missing gallery cannot fill in the answer by elimination. [Tests](../tests/test_practice.py) include a second gap where neither recent track contains the required scale. The gallery restores both matches. Removing either gallery leaves them unresolved.

### Staggered returns and confidence

At `fcf6c8a`, [return resolution](../src/domain/practice.py) adds two narrow cases for cars sharing a dominant paint. The first arrival can be considered when both gaps at first sighting were over one second and at most two seconds, motion predictions have expired, the prior cars were seen apart and the winner has its own route evidence. The later arrival can be compared with a visible resumed rival if the two were seen apart and the rival returned after the missing car disappeared. That comparison requires trusted galleries on both sides. Other claims and inconsistent motion still veto a link.

For these decisions, three distinct sampled times must support one winner. Missing support, a new winner or a gap over 250 ms resets the vote. A pending short return uses the existing two second admission budget measured from first sighting. Unresolved cases receive a review flag. The confidence measure counts consistent decisions and is not a calibrated probability.

A resumed Stint keeps its previous gallery. The first three consistent observations after resumption are withheld. Subsequent samples must still agree with at least three historical views at a comparable scale. Crowding, contradictory evidence or a long observation gap restarts the check. Sparse galleries may stay frozen. A boundary is still saved before the live service swaps the track and restarts the gate. Each car retains its own completed laps.

### Recorded comparisons

Repeat the [controlled windows](#concurrent-livery-verification) using identical detection traces. The P0.5e logs matched the baseline for all five control groups. At P0.5f the following observations changed.

* With the two reference cars suppressed from second 10 to 12.5, tracks 45 and 54 recovered numbers 1 and 5 at 12.75 and 13.85 seconds. Their next completed laps were 12.102 and 10.123 seconds. Withholding just the resumed gallery in an additional replay preserved the first return but left the second car with a new number. No recorded lap crossed the entire mask.
* Across the fourteen simultaneous reference windows, dominant number retention rose from 27 of 28 to 28. Nearby observations under a different number fell from 346 to 166. Positions over 35 pixels from the offline reference increased from 51 to 53. The additional positions at frames 895 and 1502 matched the unmasked live boxes. Agreement on a dominant number does not imply perfect positioning.
* Individual masks retained all 28 numbers. The ten absence controls stayed unchanged. Single car playback retained 39 of 40 numbers. The 0174 loss at second 20 for 15 seconds still produced a split.
* In the six longer similar paint windows, three recovered both numbers. In twelve trials with one car still absent, three recovered the correct number and nine remained unresolved. There were no takeovers of the absent number. These results did not change.

For a separate short gap diagnostic use the same live red proxies with windows (5, 1.5), (8, 1.75), (10, 1.5), (12, 1.5), (14, 1.75) and (16, 1.5). Score the first five seconds after the gap. In twelve trials with one car still suppressed, correct dominant numbers rose from two to eight. Neither build took the absent number. When both came back together, neither build recovered both in any of the six windows. Waiting for confirmation also reduced the number of reported positions in some windows. These are overlapping diagnostics on one camera, not independent validation.

### Regression and recovery

The practice suite passed 34 tests at `e1119bb` and 38 at `fcf6c8a`. The complete `python dev.py release` check passed at both stages. P0.5e ran 361 Python tests in the suite and finished all checks in 205.7 seconds. P0.5f ran 365 Python tests and finished in 198.1 seconds. Each run included 100 frontend tests, TypeScript, a production build and both Chrome exercises. Browser coverage included four viewports, playback, automatic admission, reload, assignment, camera setup and Run saving. The camera input used files.

At both commits, Windows receiver replay with FFmpeg file input reproduced the three detector traces byte for byte, including order, box coordinates, palettes and chroma. The saved position digests, displayed laps and Stint counts matched [ordinary playback](#ordinary-playback). Hong Kong still produced nineteen Stints. CPU checks compared raw tracks, timing, CSV, JSON, bird images, Trash and reopening. The sorted desktop OpenAPI schema matched the baseline.

With the same five pass procedure used for [livery costs](#cost-and-compatibility), median ordinary times in baseline, P0.5e and P0.5f order were 544, 381 and 495 ms. The corresponding masked times were 487, 383 and 517 ms. Final 99th percentile step time was 0.90 ms ordinarily and 0.95 ms with the mask. Peak traced Python memory was 690606, 720014 and 719598 bytes respectively. Two masked passes at each revision retained the same 1552 traced bytes after collection. Concurrent workloads varied. These numbers exclude decoding, storage and hardware latency.

Stop capture before reverting `fcf6c8a`, then `e1119bb` if necessary. No schema changes or media conversions are required. Reverting will not change identities already saved. Further work needs independent labels, physical camera endurance, CUDA and macOS checks.

## Historical storage verification

P0.7 started at `f2e3f7f`. Keep the owner catalogue and existing journal mode. The measurements support retaining the indexed SQLite tables. They do not establish a need to split Sessions into files or to rewrite older position tables.

### Reading a long Session

[PracticeStore](../src/web/services/practice_store.py) now reads the Session, visible Runs, Stints, track boundaries, assignments and laps from one SQLite snapshot. [History assembly](../src/web/services/practice_identity.py) groups at most 500 Stint keys in each set of queries. Admission order, track chronology, assignment order, lap numbers, review flags and API keys stay intact. Assignment validates visibility inside its write transaction and reads the resulting history once. No new schema or client contract is required. The complete response still grows with the number of Stints and laps. Retain the P1 plan for history pagination.

A Windows fixture used 100 Runs, 600 Stints, 21600 laps and 100 corrections. The previous read made 1805 SELECT calls. The new read made 10. The median of twelve local history calls went from 26.68 ms to 22.55 ms. The ordered payload digest matched after excluding random identity keys across fresh fixtures. Separate tests verify those keys survive reopening the same library. This timing excludes HTTP and rendering.

### Migration and online copies

The current [benchmark](../tests/practice_benchmark.py) uses fresh libraries, normal admissions and revision-checked corrections. Follow [Development](Development.md#practice-storage-checks) to measure recovery and online copies.

The following measurements describe the retired migration. Each historical test library started with a rowid position table, 100 successive six minute Runs at 20 Hz per car and no practice identity tables. First open adds identities and track boundaries. The original position table stays intact. The migration time excludes fixture generation and digest computation.

* Two cars produced 1440000 positions. The catalogue grew from 180662272 to 180748288 bytes. Migration took 5.67 ms. The copy took 1.299 seconds. A minute of positions took 2.49 ms at the median and 20.62 ms at the 95th percentile.
* Six cars produced 4320000 positions. The catalogue grew from 545218560 to 545382400 bytes. Migration took 9.34 ms. The copy took 3.073 seconds. A minute of positions took 3.07 ms at the median and 22.03 ms at the 95th percentile.

For each copy, the first page group triggers a finite burst of 30 new lap commits and a separate reader. The reader performs 100 indexed range queries and ten history reads. Each range contains 1200 boxes. The writer submits 20 positions per lap and waits for each commit. Both copies captured the full 30 commits in this run. Any consistent committed prefix is valid. Each restored library marked the open Stint interrupted while the original closed normally. The benchmark compares historical positions by digest, the complete historical Stint records, Session metadata and the current lap prefix. Repeating recovery must leave the result unchanged. SQLite quick and foreign key checks passed.

The measurements used SQLite 3.51.1 while other local tests ran. Median lap commit times were 12.72 ms for two cars and 12.12 ms for six. The slowest commits were 36.45 and 121.76 ms respectively. These include scheduling and lock waits. A busy library can restart a paged copy. The experiment uses a progress deadline and finite writes. Measure capture stalls under sustained hardware input before considering unattended backups.

Two more six car trials with both background reads and backup reached maximum commit waits of 32.67 and 33.95 ms. Control runs with only the writer varied from 4.31 to 54.66 ms at the maximum. All completed their 30 commits. The 121.76 ms observation is a reason to instrument P0.8. These samples cannot isolate its cause.

### Regression and rollback

At `c6640a3` the local `python dev.py release` run passed in 194.7 seconds with 352 Python tests, 100 frontend tests, TypeScript, a production build and both Chrome exercises. The [storage tests](../tests/test_practice_storage.py) include an interruption after inserting an identity. The transaction rolled back, the historical digest survived and a retry succeeded. Separate process termination, write lock and SQLite page limit tests preserved the previous committed lap. The accelerated half hour loop retained 71960 positions and 596 laps.

All three recordings reproduced the ordinary playback digests, observed Stint counts and displayed laps. The private CPU comparisons covered raw tracks, results, CSV, JSON, bird images, Trash and restart. The controlled loss logs matched P0.5c, including 39 of 40 single car trials, 28 of 28 individual masks in traffic and seven of eight simultaneous returns. The unresolved red return still needs review. None of these exercises establishes physical endurance.

This exercise uses SQLite online backup only in disposable test libraries. It does not add automatic backups to Studio. The catalogue excludes video bytes, separate analysis directories and camera files. For actual rollback, stop Studio and preserve the complete library according to [the recovery procedure](ActivityWorkspace.md#storage-and-recovery). Revert `c6640a3` and `3e6624a` in reverse implementation order to restore the earlier reader and QA selection. No conversion of existing data is needed.

## Capture under storage pressure

P0.8a uses the [disposable replay](Development.md#capture-under-storage-pressure) against the receiver and writer at `7ad6fe0`. Supply a single continuous camera clock. To compare recordings, hold the decoder, area, finish, frame order and timestamps fixed. The input digest covers callback index and timestamp. The evidence digest covers each saved box and passage, grouped by admission order and vehicle number. Counts of entries and Stints are checked separately. All probes are confined to tests.

The [trace](../tests/pressure_trace.py) counts positive presentation and callback intervals exceeding 1.6 nominal frame periods separately. The eight longest intervals retain in-flight depth, active or completed writes and producer waits. Callback intervals include image processing, encoding and scheduling. A long interval alone cannot establish missing source frames. The final failed call may have no following frame. Inspect failed writes and producer waits even if no gap was reported. Write duration includes opening SQLite and waiting for its lock. Pending depth counts unfinished batches including the one executing. Disconnect duration covers the timing and clip shutdown after receiver cleanup.

### Paced recording controls

Two local [recording excerpts](ProjectChecklist.md#fast-returns-after-short-simultaneous-losses) used FFmpeg with input pacing, a 1280 × 720 receiver, continuous recording, a finish from (490, 495) to (490, 715) and the first batch reaching 15 s. A used the track polygon. B used the full image. Measurements below are individual Windows trials with other processes running.

| Input and lock | Frames in / decoded MP4 | Peak pending | Max write ms | Max producer wait ms | Max callback interval ms | Positions / laps | Stints |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| A control | 901 / 903 | 1 | 9.6 | 9.7 | 80.4 | 5,614 / 16 | 11 |
| A 1.5 s | 901 / 903 | 2 | 1,567.0 | 1,567.2 | 1,592.8 | 5,614 / 16 | 11 |
| A 4.5 s | 460 / 459 | 1 | 3,375.2 | 3,375.3 | 82.3 | 2,682 / 5 | 7 |
| B control | 1,800 / 901 | 2 | 19.4 | 12.8 | 95.9 | 6,017 / 0 | 24 |
| B 1.5 s | 1,800 / 901 | 1 | 1,536.2 | 1,536.4 | 1,572.3 | 6,017 / 0 | 24 |
| B 4.5 s | 902 / 451 | 1 | 3,352.3 | 3,352.6 | 82.6 | 3,750 / 0 | 15 |

Both 1.5 s trials reproduced the full control clock and evidence digests. At the largest callback intervals, source frames were 33.37 ms and 16.68 ms apart. A already had one 66.73 ms source interval in the control. B had no intervals above threshold. MP4 output uses a regular 30 Hz clock. The two 4.5 s trials each failed one write, closed playable partial clips and reopened as interrupted. The committed data matched the control checkpoints through 14.748 s and 14.798 s respectively. Disconnect took another 1,234 and 1,171 ms. SQLite quick and foreign key checks passed.

### SQLite page exhaustion

P0.8d starts from `4ec6c22`. With [the same two inputs](#paced-recording-controls) and `--full --at 15`, [the replay](../tests/practice_pressure.py) limits the measurement writer to pages already allocated in its temporary database. A separate unrestricted replay checkpoints the transaction immediately before the failed write. Its full clock, evidence and clip frame counts matched the P0.8a controls. This compares committed evidence, not latency. Reading a checkpoint adds work inside the writer.

| Trial | Committed batches | Last position (s) | Positions | Laps | Stints | Decoded partial frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 21 | 14.748 | 2,682 | 5 | 7 | 459 |
| B | 26 | 15.098 | 3,786 | 0 | 17 | 480 |

Both trials raised SQLite error 13 on one write, passed quick and foreign key checks and matched their respective control digests after recovery. The first attempted batch failed immediately on A. B committed 25 more positions and then 11 more before needing another page. Do not use the instant of imposing the limit as the expected cutoff. Even with identical inputs a fresh database can have different free space within pages.

A separate local API check passed paced A and B through LiveSession in place of Windows and phone inputs. A capped at 78 pages. Repeated B libraries capped at 93, 95 and 96 pages. At 93 pages B stopped after 3,775 positions, at the other two limits it reached 3,786. The digests for both boundaries matched independently recorded control transactions. The final pair returned the [storage reason](LiveRun.md#interrupted-timing) on live status and stop, released the input and reopened without a stale warning. This limits one measurement connection only. It does not constrain the filesystem, the video writer or recovery transactions.

### Decoder sensitivity

B differed from the earlier OpenCV replay. In a separate data-only check all 1,800 FFmpeg BGR frames differed from the corresponding OpenCV images. Keeping the FFmpeg images and deriving time by frame index still produced 24 Stints and 6,017 samples. Feeding OpenCV images with the receiver timestamps produced 30 Stints and 5,560 samples. The largest timestamp difference was below 4 × 10⁻¹⁵ seconds. Compare like decoders for storage and tracking regressions. Neither count proves better recognition.

### Limits and rollback

The [synthetic regression](../tests/test_practice_pressure.py) reuses the oval video and runs without pacing. [Writer tests](../tests/test_pressure_trace.py) separately fill the two-batch queue, block the third submission and verify that rollback cannot advance the committed watermark. The probe bypasses LiveSession reconnection and the HTTP stop path. It cannot validate physical camera endurance, exhausted media, a power loss or identity accuracy. Revert the QA commit to remove these checks. There is no application or catalogue migration.
