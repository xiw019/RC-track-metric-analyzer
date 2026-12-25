# Tracking queue validation

16 December 2026 · Local branch `refactor/p0.1-tracking-jobs` · Product version 0.4.6

The starting point was `d2d9063`. Commit `062226f` captured HTTP behaviour before implementation. Commit `c25fd7a` moved ownership into TrackingJobs and replaced the service test that wrote directly into the internal job dictionary.

## Contract

Each application instance has one worker. Public snapshots contain id, video_id, status, progress and message. Only the owner may see or cancel a job. Cancellation requests set an event. The worker publishes a terminal state once it observes the request. A queued job that never starts during shutdown also reaches a cancelled state.

For linked recording jobs, a terminal error may also carry `conflict` to distinguish a changed setup or track publication from a processing failure. See [the Run input contract](Architecture.md#driving-boundaries-for-recorded-jobs).

### Terminal status retention

The queue now keeps up to 32 completed, failed or cancelled snapshots per owner for 15 minutes from completion. The limit and expiry bound memory and accommodate delayed polls. Expiry uses a monotonic clock. Reads never extend it. Expired entries become inaccessible immediately and are pruned on the next completion. Restarting the service clears history. Missing, expired and foreign IDs all return the same 404.

Only active work appears in the list. Cancelling a terminal ID returns its original snapshot without affecting newer work. A completed job records a successful publication at that time. The recording results endpoint continues to serve the latest publication. Save a session to preserve a particular result.

The history change started at `0ec86bc`. Delayed success, failure and cancellation polls failed on that revision and passed with retention. The full suite passed 241 Python and 88 frontend tests. All three CPU reruns matched the baseline for raw tracks, full responses and both exports. The browser matrix matched all 2412 telemetry values. Reverting this change restores the single job lookup and does not affect any stored results.

An active tracking or recovery job blocks further tracking and frame detection across owners. A scan already in progress can have a tracking request queued behind it. Scans do not appear in the job list. Renaming and saving check both owner and recording. The recording guard holds the existing regular lock while renaming or reading one revision. The snapshot calculation runs between two guarded revision reads. Never acquire that same lock from inside the guard. Detection waits and worker joins happen outside the lock.

## Checks performed

| Check | Baseline | Branch |
| :--- | :--- | :--- |
| Full Python suite | 234 passed | 239 passed |
| Frontend suite | 88 passed | 88 passed |
| TypeScript and production bundle | Passed | Passed |
| CPU run on 2362 source frames | 27.50 s | 26.51 s |
| Synchronous slider median for both speed units | 0.3 ms | 0.3 ms |
| JavaScript heap after the viewport exercise and collection | 6.52 MB | 6.51 MB |

The four new HTTP tests passed on the original code. Ten focused tests passed on the implementation. They covered cancellation just before publication, two owners, a scan ahead of tracking, a failed worker and retry, revision conflicts, recovery and shutdown. The full command was `python dev.py check`. The API group at that revision omitted service tests. The [current selection](../qa_plan.py) includes service and publication tests.

Run performance comparisons on the same machine with identical libraries and device settings. The CPU exercise used an existing calibration, one saved selection, motion lock, ONNX detection and bidirectional review. It included polling. Raw trajectories, measured results and CSV and JSON bytes matched. One run per revision does not establish a speed increase. Polling now reads consistent snapshots under the recording lock. Concurrent file operations can delay progress updates.

The comparison used three private recording copies with four vehicles, 9856 sample rows and 21 laps. Complete result objects and six export hashes matched on clean copies. A deterministic synthetic clip also matched for raw tracks, results, both exports and OpenAPI. The API schema had 33 paths with frontend serving disabled. Enabling frontend serving adds two static routes.

### Projection cache caveat

A subsequent comparison after Find cars changed a generated overhead URL. The same sequence reproduced the effect on the original revision and on this branch. The frame search uses a single frame projection. The next full read replaces alignment.npz and changes its modification time, which participates in the image key. Alignment content, JPEG bytes and every other result field matched. Preserve cache timestamps for strict comparison. Investigate any difference before accepting it.

### Browser exercise

An isolated Chrome runner called checkDesk using English first. It observed requests from before navigation. Four viewport sizes covered 1080 × 720, 1366 × 768, 1440 × 900 and 2560 × 1370. Both units matched all six readings at 201 positions each. Browsing analysis sent no write request. Seventeen of 21 captures matched exactly. The largest difference was below 0.0004 percent of pixels.

Additional checks covered Escape, playback, switching language and reloading, opening a different recording, saving and reopening an archive, manual addition, a real CPU car search and cancelling tracking with the published file unchanged. An injected HTTP 422 left one working analysis frame and no editor. Windows logged preview connection resets during browsing on both revisions. The isolated servers stopped. No tracking worker remained after the CPU run.

The private browser harness and fixtures stayed outside Git. Full recalibration, fresh tracking of the other two recordings, long running memory tests, CUDA, macOS, a native desktop launch and an actual upgrade were outside the initial queue run. The Windows suite used disposable fixtures.

## Track publication and recovery

R56 replaced this protocol. A publication now writes a new immutable samples file and commits one analysis row. See [recorded evidence](Architecture.md#system-rebuild-from-94622bc). The rest of this section records the retired file rotation.

The publication change starts at `286fd41`. Both tracking and gap recovery stage files in a private `.tracks.pending` directory beside the result. The caller holds the recording lock. The existing files keep their names and JSON layout. The temporary directory can require space for the incoming track, the current track and the older backup together.

1. Serialize the candidate and validate the current track. Stage the exact current bytes as the next backup. Copy the previous generation for rollback or record that it was absent.
2. Atomically replace previous.json. Until this succeeds the staged backup remains present and the visible pair is intact.
3. Atomically replace tracks.json. This consumes the candidate and commits the pair. If the candidate remains and the staged backup is gone, recovery restores the earlier backup or undoes the first rotation.
4. Remove the private files. A cleanup failure after commit is logged. Startup and the next publication retry recovery. Unrecognized files or a conflicting edit to the rotated backup stop automatic recovery and preserve the evidence.

This protocol assumes a single application writer and atomic file replacement within one filesystem. It handles a process stopping between operations. It provides no guarantee against physical disk failure or a power interruption that loses filesystem writes. Save sessions for longer history.

The failed write test first demonstrated loss of the previous generation on the parent revision. The implementation passed 21 focused tests, 250 Python tests and 88 frontend tests. Independent process exits after each replacement, with and without an existing backup, recovered the expected pair on restart in all four cases. The browser checks again matched both speed units at all 201 positions. The Windows preview connection resets described above remained visible.

### CPU regression evidence

Private copies used the same initial boxes, calibration, appearance options and CPU provider. Each revision ran the full tracker and gap review for all three videos. Raw tracks, result responses, lap times and CSV and JSON hashes matched the CPU baseline exactly. Separately, clean reads of the three existing recordings matched the historical reference across 9856 sample rows, 21 laps and six exports. No tracking thread remained after each run.

| Revision | 0174 | White | Hong Kong |
| :--- | ---: | ---: | ---: |
| Queue baseline | 30.53 s | 23.96 s | 29.54 s |
| Terminal retention | 28.29 s | 24.21 s | 30.33 s |
| Publication recovery | 28.79 s | 24.53 s | 29.54 s |
| Browser automation | 28.54 s | 24.02 s | 29.06 s |

Timings include polling. Some checks ran concurrently. Treat them as observations only.

## Browser automation

The browser branch starts at `ccce083`. Run `python dev.py browser` with Google Chrome installed. The synthetic fixture supplies known positions to the real measurement service. The runner compares six displayed fields with the response at 201 positions in each speed unit. It also checks playhead continuity, language persistence, playback and opening a saved session. A disposable bundle with an extra unit of speed failed at position zero. The runner removed its temporary library after the failure and left no worker thread.

The branch passed 250 Python tests and 88 frontend tests. The private browser exercise again matched all 2412 readings. Across 21 screenshots the largest difference was below 0.001 percent of pixels. The slider median was 0.4 ms and the collected JavaScript heap ended at 6.52 MB. These short observations cannot exclude a slow leak.

## Rollback

Revert the browser commit to remove the workflow step and its development dependency. The production runtime and recording format are unchanged.

Stop new jobs and let the current implementation resolve pending recovery before reverting the publication change. Preserve any unresolved staging directory and the corresponding recording files together. Older revisions do not understand pending recovery. No saved ZIP migration is needed.

To remove the implementation while keeping the HTTP tests, revert `c25fd7a` on the review branch and update these notes. The service test adaptation is part of that commit. Revert `062226f` as well only if removing the characterization tests. No recording, archive, model or installer migration is involved.
