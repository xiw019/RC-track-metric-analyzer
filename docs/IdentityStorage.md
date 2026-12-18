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
4. **P0.7 · Historical measurements.** Benchmark indexed queries and archive size at ten hours and multiple car counts. Keep the original input timestamps, sensor provenance, coordinate units and calibration revision. Derived metric positions and telemetry must be reproducible independently. Evaluate a separate file per Session or compressed columnar archives only after testing backup and cross file recovery. Maintain immutable videos as separate files.
5. **P0.8 · Operational checks.** Exercise process death, disk exhaustion, lock contention, camera reconnect and long hardware runs. Track pending batches, write latency, committed sample time, missed frames, distinct entries and false associations. Keep the timing board experimental until these checks and the P1 field exercise pass.

## Boundaries and recovery

Keep the current journal mode for this branch. Verify the packaged SQLite runtime and local volume before enabling WAL. An upgrade must include safe backup of a live library and a checkpoint policy. Avoid extra database services and additional desktop dependencies. The video writer remains separate from position transactions.

Compare the same recordings with and without injected observation loss. Record natural playback separately from fault injection. A match by spatial proximity is a diagnostic and cannot establish identity in a pack. Require the existing offline result and export digests, four reference lap counts and stable durable identifiers. A reduction in raw counts alone cannot justify merging cars. Use the [continuous timing verification](ContinuousTiming.md#verification-record) as the earlier reference.

Stop capture, back up the closed library and revert changes in reverse commit order to return to `dd02e5f`. Preserve added tables. Older builds can still read Stints, laps, positions and assignments. Restore a backup on a separate copy if an older build has subsequently changed associations. Never erase the only copy of an observation.
