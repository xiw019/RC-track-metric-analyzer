# Live Run and shared analysis

## Interaction

Choose a Session and start a Live Run from the Run list or Live camera. Keep video import and manual recording available. Explain the experimental timing, resource demands and risks before capture. Offer All cars and Selected cars independently of video storage. Default to All cars and data only. The live detector runs on CPU. A dedicated GPU helps supported offline analysis. Never infer the active engine from hardware availability.

Stabilize the camera and frame the whole track. Confirm to calibrate. Show camera and metric reference together in the Run workspace. Check the saved finish against the current camera view. Group defaults by device and pinned revision, falling back to the Session for an unpinned track. A driver can bypass reuse before detection. Save manual lines and confirmed projections only when timing starts. Automatic reuse never refreshes the reference edges. Start discovery when valid marks are supplied. Manual marking remains available. A sustained change invalidates the map and closes active Stints. Resume only after a fresh setup.

## Stages

1. L1 creates a single durable Run per explicit capture. A receiver restart, empty track or new view ends observation continuity without changing Run identity. Save the projection associated with each Stint. End Run and crash recovery close open records. Keep the previous API behavior when scope is omitted.
2. L2 shares the standings, lap selection, comparison and speed trace interface across recording results, active Runs and completed timing records. Separate capture from rendering. Reading a previous lap cannot stop the receiver. Avoid synthetic video timelines. Data only stores no camera pictures. Never display physical speed without calibration.
3. L3 checks both admission modes, reload, track loss, interrupted storage, scoped reads, live comparison and reopening. Compare real recordings with Windows 0.4.15. Run the release suite, package tests and GitHub checks. Verify the public download.

## Ownership and recovery

The camera lease owns one writer. SQLite owns the Session, Run, Stints, passages and samples. The browser owns view selection only. Raw recording and driving clips remain separate assets. Do not rewrite completed positions when a map changes. Do not compare positions across unrelated projections. Reject reads from other Sessions or trashed Runs.

### Interrupted timing

The receiver watchdog measures time waiting for input. A synchronous frame callback can block on the writer. Restart the eight-second input timer when the callback returns. This avoids blaming the camera for processing delays. It does not bound a callback that never returns or prevent a physical source from dropping frames under pressure.

Only failed automatic timing sets `timing_failed: true` on the status response. Keep the existing waiting state and disable tracking, even if a pre-failure picture is buffered. The [camera session hook](../frontend/src/live/useCameraSession.ts) retains the Run and the read-only workbench. A disconnected camera can reconnect. Video-only failure continues timing. Both omit this flag.

An interrupted stop, including a failed final catalogue write, returns HTTP 503 with the existing detail and `X-Timing-Failed: 1`. The camera lease is released. The user can review committed results and refresh the Session on return. For a missing or unmarked stop response, query status before offering another command. An idle input alone cannot confirm which measurements reached storage. Never replay the stop automatically. Reopening the library reconciles open records after an unsuccessful final write.

A failed timing status can also carry \`timing_failure: "storage_full"\`. The corresponding flagged 503 can include \`X-Timing-Failure: storage_full\`, even when the failure first occurs at close. Use this reason only for SQLite FULL or an operating system ENOSPC error, including an explicit exception cause. A cleanup error cannot erase that evidence. Lock timeouts, photo retention limits, video-only warnings and unmarked 503s do not establish storage exhaustion. The driver can review committed laps, close the input and free space before starting a new Run. No automatic deletion or retry occurs.

See [camera tests](../tests/test_windows_camera.py), [watchdog tests](../tests/test_live.py) and [browser recovery](../frontend/tests/timingFailure.browser.mjs). The new fields are optional. Reverting this stage restores the earlier status, timeout and navigation behavior without changing saved data.

Roll back the UI before reverting the optional live contract. Preserve additional tables and the existing library. Earlier builds can still read Sessions and practice history. Keep copies of recordings and installer checks outside Git. Long duration hardware trials remain separate from replay evidence.
