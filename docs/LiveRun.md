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

Roll back the UI before reverting the optional live contract. Preserve additional tables and the existing library. Earlier builds can still read Sessions and practice history. Keep copies of recordings and installer checks outside Git. Long duration hardware trials remain separate from replay evidence.
