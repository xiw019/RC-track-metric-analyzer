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

## Development sequence

1. **P0.5a · Identity.** Preserve the existing short association window and twenty second departure rule. Compare a confirmed new track with missing open Stints using first sighting, elapsed time, position, size and accumulated appearance. Require a unique match in both directions. Exclude simultaneous tracks and ambiguous contacts. Single colour requires supporting geometry. Restart the provisional lap clock across a loss while retaining completed laps. Verify returns, fresh arrivals, identical competitors, noise and misleading colour.
2. **P0.5b · Durable links.** Add owner scoped identity records and track boundaries in the existing database. Support libraries from before this change. Store each new association with the same transaction as its admission or resumption. History exposes the links and correction audit without copying samples. Test migration, restart, isolation, Trash and conflicting edits.
3. **P0.6 · Streaming writes.** Use a single bounded position queue per active capture. A writer thread owns its connection. Submit immutable batches approximately every second or at 600 points. Apply backpressure on saturation. Completed laps, identity changes and closure wait for ordered commits. Surface errors and leave the last durable evidence recoverable. Test blocked storage, failed transactions, queue bounds and resource release. Compare memory and throughput with the existing thirty minute simulation.
4. **P0.5c · Dense traffic follow up.** Label competing cars frame by frame at the four unresolved Hong Kong gaps and independent close passes. Record incorrect merges, splits, missed laps and time to reacquire separately. Require fewer splits with no additional incorrect merges and unchanged reference laps. Keep reciprocal evidence and avoid raising timeouts to hide a split.
5. **P0.7 · Historical measurements.** Benchmark indexed queries and archive size at ten hours and multiple car counts. Keep the original input timestamps, sensor provenance, coordinate units and calibration revision. Derived metric positions and telemetry must be reproducible independently. Evaluate a separate file per Session or compressed columnar archives only after testing backup and cross file recovery. Maintain immutable videos as separate files.
6. **P0.8 · Operational checks.** Exercise process death, disk exhaustion, lock contention, camera reconnect and long hardware runs. Track pending batches, write latency, committed sample time, missed frames, distinct entries and false associations. Keep the timing board experimental until these checks and the P1 field exercise pass.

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

## Boundaries and recovery

Keep the current journal mode for this branch. Verify the packaged SQLite runtime and local volume before enabling WAL. An upgrade must include safe backup of a live library and a checkpoint policy. Avoid extra database services and additional desktop dependencies. The video writer remains separate from position transactions.

Compare the same recordings with and without injected observation loss. Record natural playback separately from fault injection. A match by spatial proximity is a diagnostic and cannot establish identity in a pack. Require the existing offline result and export digests, four reference lap counts and stable durable identifiers. A reduction in raw counts alone cannot justify merging cars. Use the [continuous timing verification](ContinuousTiming.md#verification-record) as the earlier reference.

Stop capture, back up the closed library and revert changes in reverse commit order to return to `dd02e5f`. Preserve added tables. Older builds can still read Stints, laps, positions and assignments. Restore a backup on a separate copy if an older build has subsequently changed associations. Never erase the only copy of an observation.

## Verification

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
