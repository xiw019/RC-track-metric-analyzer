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

### Capture commands across windows

Every active status carries a `capture_id`. The client sends it as `X-RC-Capture` on record, stop, track detection, map decisions, marks, arm, choose, find and car selection. Take the ID from the view that issued the action. Never replace it with a later status when retrying. The server rejects missing and obsolete IDs with 409 on an active capture before a stop can release the camera. An idle camera returns 404. Starting a new capture uses its own admission check.

A manual preview uses its preview ID. A recording uses a separate ID, even on the same device in the same Session. Accepting Start recording immediately invalidates the preview controls while the receiver switches. JPEG responses carry the capture ID. A window discards mismatched pictures and clears its frame cursor and unfinished marks when the ID changes. Timing board and history continue to receive status independently of pictures.

Closing a preview is safe without confirmation. Discarding a manual recording requires confirmation even if the last status said it was too short to save. A lost stop response triggers a status read. If the camera is off, review the updated Run list before assuming the save succeeded. A failed import can leave the only video in the recovery folder shown in the warning.

### Manual preview reconnect

Each manual preview frame carries `X-Preview-Id` from the same locked snapshot as the image and frame number. The [preview hook](../frontend/src/live/useCameraPreview.ts) waits until a matching frame has been drawn before enabling recording, detection or drawing. Status and image requests may arrive in either order. A new preview clears the old cursor and unfinished edits. The [camera tools](../frontend/src/live/CameraTools.tsx) share the same visibility gate as the overlay.

A local retry sets `retrying_camera` until the first new picture or a terminal failure. Disconnecting a manual preview that delivered frames rotates `preview_id` and clears the in-memory marks. An empty format fallback does neither. The saved defaults on disk are unchanged. Recording requires the current preview ID. The preview ID on a drawing or scan request must agree with the capture header. The receiver rechecks the active preview under its frame lock. An intentional handoff retains the approved marks and starts a new recording clock. If the command response is missing, reconcile with a read before showing controls again.

See the [disconnect regression](../tests/test_windows_camera.py) and [browser checks](../frontend/tests/previewReconnect.browser.mjs). Keep the served assets paired with their backend. A client expecting tagged frames will wait on an older server that omits the header. Revert this change as a unit to restore earlier behavior. No storage migration is required.

#### Replay evidence from `02d3e1d`

Two [local excerpts](IdentityStorage.md#paced-recording-controls) replaced the DirectShow source in the Windows receiver. The first preview ended after 2.1 seconds. The second started at source time 4 s. Each stale recording, mark and scan request returned 409 without creating a file. A fresh recording from source time 9 s produced exactly one Run per trial. Its single MP4 decoded through 135 frames for A and 270 for B, both 4.5045 s long. No preview duration was included.

Separate automatic trials ran 9 s from 0 s and 12 s in each excerpt, with a real retry delay and manual rearming after loss. No additional measurements were written until rearming. A kept all 1,513 earlier positions in 2,951 total. B kept all 2,032 in 3,888. Both short trials recorded zero laps. In another A trial split at 17 s, all 3,131 positions and six passages before the split matched the beginning of the final 5,091 positions and eight passages. Each automatic trial produced one Run and two decodable clips. Counts depend on when the operator arms the camera. These are continuity checks only. Physical device resets and long recording sessions remain unverified.

### Interrupted timing

The receiver watchdog measures time waiting for input. A synchronous frame callback can block on the writer. Restart the eight-second input timer when the callback returns. This avoids blaming the camera for processing delays. It does not bound a callback that never returns or prevent a physical source from dropping frames under pressure.

Only failed automatic timing sets `timing_failed: true` on the status response. Keep the existing waiting state and disable tracking, even if a pre-failure picture is buffered. The [camera session hook](../frontend/src/live/useCameraSession.ts) retains the Run and the read-only workbench. A disconnected camera can reconnect. Video-only failure continues timing. Both omit this flag.

An interrupted stop, including a failed final catalogue write, returns HTTP 503 with the existing detail and `X-Timing-Failed: 1`. The camera lease is released. The user can review committed results and refresh the Session on return. For a missing or unmarked stop response, query status before offering another command. An idle input alone cannot confirm which measurements reached storage. Never replay the stop automatically. Reopening the library reconciles open records after an unsuccessful final write.

A failed timing status can also carry \`timing_failure: "storage_full"\`. The corresponding flagged 503 can include \`X-Timing-Failure: storage_full\`, even when the failure first occurs at close. Use this reason only for SQLite FULL or an operating system ENOSPC error, including an explicit exception cause. A cleanup error cannot erase that evidence. Lock timeouts, photo retention limits, video-only warnings and unmarked 503s do not establish storage exhaustion. The driver can review committed laps, close the input and free space before starting a new Run. No automatic deletion or retry occurs.

See [camera tests](../tests/test_windows_camera.py), [watchdog tests](../tests/test_live.py) and [browser recovery](../frontend/tests/timingFailure.browser.mjs). The new fields are optional. Reverting this stage restores the earlier status, timeout and navigation behavior without changing saved data.

Roll back the UI before reverting the optional live contract. Preserve additional tables and the existing library. Earlier builds can still read Sessions and practice history. Keep copies of recordings and installer checks outside Git. Long duration hardware trials remain separate from replay evidence.
