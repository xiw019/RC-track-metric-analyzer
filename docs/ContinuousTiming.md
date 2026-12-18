# Continuous practice timing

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

## Recovery and rollback

Close open Stints at the last durable observation on interrupted capture. Preserve completed laps. Never bridge a clock reset or camera outage. Restart monitoring explicitly in the same Session. Retain previous runs, clips and vehicle assignments. A software rollback starts with stopping capture and copying the entire user library while Studio is closed. Revert dependent commits in reverse order or return to `668f03e`. Older builds can display ordinary Runs and linked recordings but ignore the extra timing tables. Keep the database and any unlinked files for a later recovery. Never delete recordings as a rollback step.

Run targeted tests after each step. Before integration run the full local release checks, compare the three private CPU baselines and exercise the automatic path separately. Offline equivalence cannot establish live identity accuracy. Keep captures and local results out of Git.
