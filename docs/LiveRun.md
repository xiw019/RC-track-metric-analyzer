# Live Run and shared analysis

## Interaction

Choose a Session and start a Live Run from the Run list or Live camera. Keep video import and manual recording available. Explain the experimental timing, resource demands and risks before capture. Offer All cars and Selected cars independently of video storage. Default to All cars and data only. The live detector runs on CPU. A dedicated GPU helps supported offline analysis. Never infer the active engine from hardware availability.

Stabilize the camera and frame the whole track. Confirm to calibrate. Show camera and metric reference together in the Run workspace. Check the saved finish against the current camera view. Group defaults by device and pinned revision, falling back to the Session for an unpinned track. A driver can bypass reuse before detection. Save manual lines and confirmed projections only when timing starts. Automatic reuse never refreshes the reference edges. Start discovery when valid marks are supplied. Manual marking remains available. A sustained change invalidates the map and closes active Stints. Resume only after a fresh setup.

## Capture ownership

The desktop requests `guarded=true` on start. Status returns a new `capture_id` for each opening, including manual preview. Frame cursors, matching and commands carry `X-Live-Capture`. The service rejects missing or mismatched IDs on guarded captures. Reload reads the current status. Reconnection within the same capture keeps the ID. Read a map by its unique image key. Clients that omit the flag retain the original contract for their own captures.

An optional preference failure leaves the actual timing status visible and sets `setup_warning`. A failed measurement transaction still interrupts timing. Never retry a mutation against a different capture.

## Current finish across cameras

When a candidate needs review, pause the manual editor and offer separate decisions. The live action `confirm` accepts the match and can reuse a visible projected line. The action `align` accepts only the pose. It leaves timing idle for a redraw. The action `decline` rejects the match. All three require a fresh proposal token and the same map. The recording contract stays unchanged.

Each redraw on a detected map publishes a fresh live floor snapshot in metres and a camera default in pixels within one track catalogue transaction. The source map ID identifies the snapshot. Other cameras must review a projection from this snapshot before their defaults can be used again. A confirmed projection does not replace the snapshot. A phone can contribute a reference but does not acquire a persistent camera identity.

Scope keys include the pinned revision or private Session. Recordings continue to use the original reference. Live matching uses the scoped snapshot when present. Earlier defaults without a snapshot stay readable. Older defaults lack local edge evidence until a new line is saved. New defaults compare edges in both directions near the finish as well as verifying the full view. Empty or conflicting local evidence requires review. A grid match alone cannot establish a common lane.

## Live phases

For scoped Runs, `phase` is the driver's current step and `has_timed` records whether setup has ever armed this Run. Keep setup visible until the first valid marks. After that, retain the standings and lap selection through rescans and reconnects. An obscured view suspends new observations. Suppress departure labels until observations resume. The existing `tracking` flag continues to describe arming for older clients. A four second deadline bounds individual preview reads. A stalled read never repeats a command.

## Admission, recording and results

In selected mode an accepted request is pending until an observed candidate is admitted. A missed candidate expires. Never transfer the selection by appearance. The current lap field distinguishes waiting for a valid crossing from a rejected reverse passage. The direction rule still comes from the first crossing in that Stint.

Continuous video begins when timing is armed. It stays active through a map pause as long as frames arrive. A gap or reconnect closes the current file. Resume in a separate playable part attached to the original Run. Initial setup remains a preview. Data only keeps no video. Driving clips remain tied to attendance.

Summary reads show unresolved identity checks until assignment. A Stint closed by loss, disconnection, a gap or interruption marks that car's history. Keep this evidence visible when the Run is reopened.

## Finish placement

After detection the overhead map owns both endpoints of the timing line. The camera still owns the area polygon and provides a fallback when no map exists. The client inverts the SVG screen transform and sends map pixels with `finish_space=overhead` and the current `track_id`. The server checks the map, reverses its projection with lens correction, then validates both camera endpoints before arming. Reject a stale or obscured map. A rejected setup must leave previous marks intact.

The default request still uses camera pixels. Keep that coordinate system for the crossing detector, saved defaults and legacy clients. Layout matching uses metres. Never use the display grid spacing as a conversion factor.

## Stages

1. L1 creates a single durable Run per explicit capture. A receiver restart, empty track or new view ends observation continuity without changing Run identity. Save the projection associated with each Stint. End Run and crash recovery close open records. Keep the previous API behavior when scope is omitted.
2. L2 shares the standings, lap selection, comparison and speed trace interface across recording results, active Runs and completed timing records. Separate capture from rendering. Reading a previous lap cannot stop the receiver. Avoid synthetic video timelines. Data only stores no camera pictures. Never display physical speed without calibration.
3. L3 checks both admission modes, reload, track loss, interrupted storage, scoped reads, live comparison and reopening. Compare real recordings with Windows 0.4.15. Run the release suite, package tests and GitHub checks. Verify the public download.

## Ownership and recovery

The camera lease owns one writer. SQLite owns the Session, Run, Stints, passages and samples. The browser owns view selection only. Raw recording and driving clips remain separate assets. Do not rewrite completed positions when a map changes. Do not compare positions across unrelated projections. Reject reads from other Sessions or trashed Runs.

Roll back the UI before reverting the optional live contract. Preserve additional tables and the existing library. Earlier builds can still read Sessions and practice history. Keep copies of recordings and installer checks outside Git. Long duration hardware trials remain separate from replay evidence.
