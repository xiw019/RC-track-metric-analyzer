# Live mode review

**Implementation update.** This document preserves the original findings for reproduction. See [Live Run](LiveRun.md) and [the checklist](ProjectChecklist.md#live-mode-review) for current behavior. The source links below use the reviewed line positions.

* L4.1 guards desktop commands and separates preference warnings from timing failures.
* L4.2 versions the scoped live reference and checks new edge evidence around the gate. Legacy defaults do not have the local evidence until a new save.
* L4.3 and L4.4 expose setup, obstruction, recovery, selection expiry and reverse crossings. The driver can confirm an alignment separately from its line. The crossing rule is unchanged.
* L4.5 records continuously after arming when selected and carries timing gaps and identity checks into reopened summaries.
* L4.6 exercises synthetic storage. A full day of camera operation, long browser sessions and low disk conditions remain field checks. Opening a scoped Run still reserves an entry. An empty setup can be moved to Trash from the Run list. There is no automatic deletion or in place reset of a running lap clock.

The original review covered Windows 0.4.18 at `aefd826` and the overhead editor in `f3ea952`. File positions refer to the latter. Only the editor and its validation had changed at that point. A probe uses an isolated catalogue and simulated inputs. Inspection identifies a reachable code path without claiming a field failure.

## Driver experience

The main problem is the meaning of “live”. A picture can be current while the map is unusable. A Run can exist without any pictures. Timing can be armed with no admitted vehicle. Capture, valid timing and durable storage need separate indicators and one clear next action.

1. **Open a Session.** Offer Live Run as the main action. Put manual video capture beside it as a separate task. Show the experimental CPU warning before opening. Keep all cars and data only as defaults. Show the video policy independently.
2. **Frame the circuit.** Reserve one Run. Show the moving picture and a single instruction to secure the camera and include every corner. Provide a way to abandon an empty setup. Do not discard an outing with evidence.
3. **Check the map.** Start detection on confirmation. Keep the picture moving. Verify the complete layout and the lane around the finish. Reuse a verified default. For a changed angle, show the proposed overlay and let the driver accept the layout and choose whether to use its line. Offer a manual fallback with explicit limits.
4. **Place the timing line.** Highlight the overhead view. Click the two edges of one lane. When no outline is available, ask for the area first. Confirm what will start automatically. Make correction possible before the first crossing. Keep the original camera visible.
5. **Wait for cars.** Show detector warmup, then waiting. In all cars mode admit confirmed vehicles automatically. In selected mode show a pending choice until admission or expiry. Distinguish a car on track, a running lap after its first crossing and a completed lap after its next valid crossing.
6. **Drive and inspect.** Keep the live picture, map and cumulative standings together. Show the current Stint separately. Inspect earlier laps while capture continues. Reveal uncertainty and missing data where the driver reads the result.
7. **Handle interruptions.** Label a blocked view immediately. On loss, close affected Stints and preserve the Run. Explain whether video continues. Recheck the view after reconnecting. Require new selection after identity loss. Never time across an unknown interval.
8. **End and reopen.** Finalize once, show saved laps, recordings and any interruption, then return to the same Session. A retry must resolve the original operation.

## Current ownership

`ActivityWorkspace` → `LiveCamera` and `CameraPicker` → desktop routes → one `LiveSession` → Windows or phone receiver. A scan creates a `TrackMap`. Recognition reads the track library. A scoped request reserves one Run. Automatic frames pass through `Continuous`, `Discovery`, `Practice`, `Attendance` and `Gate`. The ordered writer commits samples and passages to SQLite. `Clips` publishes optional video. The workbench joins current status with independently polled committed results. Manual recording uses a separate tracker and imports video on save. Older automatic clients can omit scope and group Runs by attendance.

Keep the desktop entry available during retries, explicit scope, one capture owner, capture timestamps, bounded preview, ordered transactions, per Stint geometry, conservative selection and explicit review of changed views. Keep the wall clock separate from media time. No new database, framework or recognition model is needed to address the workflow.

## P0 · Wrong evidence or wrong operation

### 1. A camera change can revive a superseded line

**Probe.** Using the texture fixture in `tests/test_windows_camera.py`, draw at y = 200, end, opt out of reuse and draw at y = 350 in the same Session. The original camera now uses 350. Translate the scene 40 pixels right and 20 down on a second device. Confirm its proposal. The returned line runs from (340.01, 219.95) to (440.01, 219.96). The latest line would be at 370. The confirmation step still occurs.

[Device defaults](../src/web/services/track_library.py#L133) replace their row. [Session reference creation](../src/web/services/track_recognition.py#L142) keeps the first snapshot. [Proposal projection](../src/web/services/track_recognition.py#L126) reads that snapshot, and [confirmation](../src/web/routes/live.py#L236) can arm it. Distinguish layout identity from the selected timing line. Keep a versioned line in reference coordinates when alignment is verified. Invalidate stale proposals on redraw. If the change is local or cannot be mapped, request a new line. Preserve historical geometry and pinned revisions.

### 2. Same camera can hide a changed layout

**Probe.** Add a horizontal rail across the vertical stripes in `test_live_track.scene`. The [view check](../src/live/track.py#L49) still returns true. It tests the fraction of old edge samples near new edges. Extra edges can leave that fraction high. [Automatic reuse](../src/live/session.py#L317) can then bypass layout review and arm immediately. This is a synthetic counterexample. Its field frequency is unknown.

Retain fast view checks for obstruction detection. Require independent evidence near the finish before automatic reuse. With conflicting landmarks, show the difference and wait for confirmation. Test a moved inner barrier, one tile translation, partial blockage and a verified unchanged view before adjusting thresholds.

### 3. A late command can end another outing

**Probe.** Stop A, start B, deliver the same stop body again. The service returns to off and B closes. The [stop body](../src/web/routes/live.py#L76) carries only the save flag. [Stop](../src/web/routes/live.py#L357) acts on whichever lease is current. A lock serializes calls but cannot identify their intended owner. The browser [submits only the flag](../frontend/src/live/LiveCamera.tsx#L323). This was a deliberately repeated request. Normal browser retries cover reads only.

Return a capture identifier even in manual preview. Bind mutations and frame cursors to it. Reject stale commands or return the original completion for a repeated stop. Test late stop, discard, detect and manual marks across two captures. Retain map IDs, preview IDs and choice tokens for their narrower purposes.

### 4. A failed save can leave timing active

**Probe.** Raise `OSError` in `RecordingStore.atomic_json` on a valid setup request with `begin=true`. The request raises and the next status reports tracking true. [Marks](../src/web/routes/live.py#L258) arm timing before writing preferences. [Remembering a finish](../src/web/routes/live.py#L113) can also log a failure without telling the driver. Retrying can conflict with an already armed Run.

Separate required measurement state from optional defaults. Return the actual armed state and a visible warning when only preferences fail. If a required write fails, prevent admission and finalize the interruption. Verify with fault injection before and after arming. The editor rollback covers rejected geometry only.

## P1 · Loss, misleading feedback and recovery

### 5. All video has silent gaps

**Probe.** Count calls to the clip sink with continuous policy. Before arming the count stays zero. After arming, the first clear frame and two obscured frames reach the sink. The third obscured frame invalidates the map. Later frames stop reaching the sink despite a connected camera. [Picker](../frontend/src/live/CameraPicker.tsx#L85), [frame dispatch](../src/live/continuous.py#L42), [map invalidation](../src/live/session.py#L266).

Decide whether coverage starts on opening or on timing confirmation. Show the exact interval before capture. If the promise is continuous capture throughout a Run, drive video independently of calibration and surface unavoidable gaps. Preserve data only privacy. Keep driving clips tied to admission. Verify clip boundaries, playable duration and attachment after loss and storage failure.

### 6. The display cannot explain why timing paused

**Probe and inspection.** On two failed view checks [processing](../src/live/continuous.py#L45) skips measurements and clears the board. [Status](../src/live/session.py#L499) still reports ready and tracking. The [guide](../frontend/src/live/LiveCamera.tsx#L591) can describe an empty circuit. The [standings](../frontend/src/analysis/workbench/RunWorkbench.tsx#L282) infer off track from absence. The first nine [background frames](../src/live/discovery.py#L20) also produce no candidates. A disconnected Windows receiver can be retrying while the [header](../frontend/src/live/LiveCamera.tsx#L479) says stopped.

Expose one backend phase and reason for setup, warming, waiting, timing, obscured, lost, reconnecting, finalizing and interrupted. Report video and storage health separately. Preserve completed laps during rescan. Test captions and controls in both languages on a brief cover, sustained shift, unplug and recovery.

### 7. An accepted car click can vanish

**Probe.** Make one candidate visible, choose its token, then supply an empty observation followed by the same track. Neither update admits the car. [CarChoices](../src/live/practice.py#L65) clears pending tokens on its next update. The [route](../src/web/routes/live.py#L298) has already acknowledged the click. The [UI](../frontend/src/live/LiveCamera.tsx#L304) has no outcome. Candidate positions also arrive on status polls while video advances separately.

Keep the rule that selection cannot transfer by appearance. Show pending, admitted or expired. Tie the displayed candidate to a frame or use a stable numbered target. Test a missed frame, two crossing cars and a repeated click. Never admit a replacement without consent.

### 8. A wrong first passage can suppress later laps

**Probe.** Cross a vertical finite gate once from left to right. Drive repeated circuits crossing from right to left and return outside its endpoints. Allow more than a second per lap and stay within the sampling limits. [Gate](../src/domain/practice.py#L531) retains the first direction even when it clears the running start. The synthetic sequence yielded no completed lap. The driver receives no explanation.

Keep reverse crossing rejection. Show direction and first passage state. Offer a supervised reset between Stints while preserving completed laps. Evaluate real pit exits before changing any timing math.

### 9. A valid map can still start the wrong operation

**Inspection.** A ready map unlocks [analysis tabs](../frontend/src/live/LiveCamera.tsx#L1020) before a valid area or line is guaranteed. [Saving either mark](../frontend/src/live/LiveCamera.tsx#L260) starts a scoped Run when the other exists. [Match review](../frontend/src/activity/TrackMatch.tsx#L143) and manual placement can appear together. Confirmation can accept both the layout and a projected line. [Arming](../src/live/continuous.py#L28) requires area overlap but cannot certify a single lane. Automatic timing locks editing.

Present one primary action for each phase. Resolve recognition or explicitly skip it before placement. State what a second click or confirmation will do. Provide a safe correction path. A correction after timing starts must open a new measurement interval and preserve earlier geometry.

### 10. Results lose evidence about confidence and interruptions

**Inspection.** [History](../src/web/services/practice_identity.py#L51) reconstructs review flags. The [summary](../src/web/services/run_analysis.py#L29) omits them, and the [client type](../frontend/src/analysis/workbench/runData.ts#L42) drops termination reasons. Review warnings depend on active cars. [Trace comparison](../frontend/src/analysis/workbench/RunWorkbench.tsx#L76) cannot distinguish a limited trace from incompatible views. Every scan receives a new map ID. Accepting a match does not transform historical paths into a common view.

Carry review, interruption and availability through reopening. Explain missing paths precisely. Preserve strict overlay checks until both views have a verified shared transform. Use Hong Kong replay to inspect identity uncertainty, with independent labels for any accuracy claim.

## P2 · Operational cost and usability

### 11. An empty setup looks like a completed outing

**Probe.** Open a scoped Run with no arriving frames, then end. One Run remains. [Reservation](../src/web/services/practice_store.py#L114) is intentional. Manual preview has different semantics. Explain the reservation and offer a reversible cancel action for genuinely empty setups. Keep named drafts and any saved evidence unless explicitly discarded.

### 12. Long sessions can accumulate work and hide latency

**Inspection.** [Receiver](../src/live/receiver.py#L125) invokes detection, ordered commits and [video writes](../src/live/clips.py#L63) on its read path. [Delay](../src/live/session.py#L512) measures time since processing, so steady processing of stale frames may look current. The [preview loop](../frontend/src/live/LiveCamera.tsx#L176) has no per request deadline. [Status reads](../frontend/src/live/cameraRead.ts#L13) do. A hung preview may remain frozen while status advances.

[Summary reads](../src/web/services/run_analysis.py#L32) page laps but return every Stint. [Rows](../frontend/src/analysis/workbench/runData.ts#L91) retain all laps and rebuild on each delta. The manual tracker [copies the timestamp prefix](../src/live/session.py#L246) every sixth frame. Measure capture age, queue wait, preview age, browser heap and finalization duration under slow disk and CPU load. Bound preview retries. Profile many Stints before adding caches or workers. Never silently drop timing evidence.

## Delivery sequence

1. Protect capture ownership and make setup outcomes truthful. Replay stale commands and fail preference writes. Roll back the optional client contract and server changes together.
2. Separate finish provenance from layout matching. Test redraw, changed angle, changed barrier and unchanged view. Keep old references readable. Disable uncertain reuse if verification fails.
3. Unify phase reporting and admission feedback. Exercise both scopes, both languages, reload and loss. Keep the existing camera and timing engines available during rollback.
4. Define video coverage and surface result quality. Inspect saved clips and reopen interrupted Runs. Compare original samples and passages. Roll back the new presentation independently and preserve saved evidence.
5. Profile a full day on hardware. Include small screens, a moving camera, crowded traffic, a stalled encoder and low storage. Require bounded resources, clear gaps and no silently reassigned car before unattended use.

## Verification and limits

**L4 follow up.** Through L4.6, `python dev.py release` passed 403 Python tests, 100 frontend tests, TypeScript, production build and both Chrome exercises in 271.3 seconds. An intermediate browser check expected the earlier preview label after failed calibration. The corrected assertion checks manual setup and still verifies moving pixels. The three fixed mark replays matched the original 0.4.18 detection files, position digests, Stint summaries and lap durations at millisecond precision. White had 4,122 samples, 0174 had 2,171 and Hong Kong had 10,660. The Chinese 0174 browser workflow verified three Runs, including default reuse and redraw. Browser replay restarts the input after arming. Its camera clock can vary slightly between trials.

The shift probe now returns a projected line at y = 369.95 and 369.96 after the redraw. A newly saved local edge check rejected an added rail. The stale stop probe requires the new guarded contract. Older clients retain their original behavior for captures opened without it. Preference write failures now return the current timing state and a warning. The synthetic storage trial is documented in the [checklist](ProjectChecklist.md#live-mode-review).

After separating alignment from line reuse, `python dev.py changed` passed 74 Python tests, 100 frontend tests, the production build and both Chrome exercises in 135.6 seconds. The browser exercise used a controlled review proposal. The backend independently matched a shifted texture. The Chinese 0174 workflow also passed again.

### Original editor baseline

**Automated checks.** During development `python dev.py changed` passed 75 Python tests, 100 frontend tests, the production build and both Chrome exercises in 130.1 seconds. After final validation changes `python dev.py release` passed 394 Python tests, 100 frontend tests, TypeScript, production build and both Chrome exercises in 257.5 seconds. Coverage included English and Chinese interaction, four analysis viewport sizes, camera service recovery, manual fallback, both admission modes, comparison while timing and reopening. The English map interaction used a forced square viewport to exercise padding, cancellation and scaled clicks. The automated release command does not publish software.

The probes for findings 1 through 8 and 11 ran against both the preserved Windows 0.4.18 Python source and the current checkout with disposable catalogues. They share the camera fixture, texture and synthetic scene from [Windows tests](../tests/test_windows_camera.py#L20) and [map tests](../tests/test_live_track.py#L20). Frame delivery and faults were simulated for these probes. No production catalogue was changed. The device and Session names in the examples are incidental.

**Browser replay.** A private 0174 file supplied the camera stream. Playback restarted at arming to make the first crossing repeatable. The Chinese UI completed three scoped Runs at 1600 × 900. The first gate recovered the intended camera points (757, 395) and (919, 414) within 0.02 pixels. The first completed lap took 5.335 s. The second Run reused the saved endpoints. With reuse disabled the third recovered (750, 394) and (915, 418) within the same tolerance. No MP4 was created. These are coordinate consistency checks. They say nothing about surveyed floor accuracy. An early replay used an ambiguous SVG locator and later used camera proportions for a map click. The corrected harness targets the map and checks the recovered points.

**Automatic replay.** Three independent recordings ran through the Windows receiver with fixed camera marks and the data only policy. Compared with preserved 0.4.18 output, all three detection files matched byte for byte. Position digests, Stint summaries and lap durations rounded to milliseconds agreed. These runs exercise automatic timing independently of the editor.

* White produced 4,122 position samples, one Stint and 13 laps.
* 0174 produced 2,171 samples, one Stint and four laps of 5.335, 5.172, 5.368 and 5.350 seconds.
* Hong Kong produced 10,660 samples and 19 numbers across 19 Stints. Four numbers recorded two laps each. Proximity to the two reference cars favored numbers 3 and 5. Neither proximity nor matching the baseline proves identity accuracy or the physical car count.

**Storage.** One synthetic Stint with 150,450 positions and 1,003 laps returned pages of 500, 500 and 3 in order. A trace reopened and the final status was stopped. Across 250 empty delta polls, median latency was 1.51 ms and p95 was 1.83 ms. Python retained 6,524 additional traced bytes between collections after warmup. This does not measure native memory, browser growth, continuous capture or large numbers of Stints.

**Untested here.** Physical USB and phone hardware, a full day at the track, macOS, packaged desktop interaction, a fresh installer and new export comparisons remain outside this review. Existing report formats, tracking parameters and stored measurement formats were left unchanged. Private recordings, fixtures containing local paths and screenshots stay outside Git.
