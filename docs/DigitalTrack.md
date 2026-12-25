# Digital Track and camera registration

**Design and delivery · 19 December 2026**

## Windows 0.4.17 scope

D3 freezes independent cases before matching. D4 proposes a camera pose for explicit review. First rank immutable maps from this owner's library. A calibrated recording or a new Live Run can also use a confirmed local reference. Compare real distances in metres. Grid spacing and venue names alone never establish identity. A proposal must not overwrite a Session pin, change a published map or recalculate a lap. Revalidate inputs at confirmation. Leave manual alignment available.

Windows 0.4.15 implements D1 and D2 in the [activity workspace](ActivityWorkspace.md). Edit a metric map, pin one revision to a Session and manually register each calibrated view.

This is the mapping portion of the [Session plan](SessionPlan.md). A driver should be able to visit A Track on Thursday, move the camera between outings and compare driving lines in the same corner. Each recording keeps its own calibration. A reusable map gives the corner a stable location.

## Implementation contract

**D1.** [LayoutEditor](../frontend/src/activity/LayoutEditor.tsx) starts with a rectangle, saved limits or an immutable revision. A draft lives in React until publication. Make numerical changes or drag vertices. The server validates the outline, disjoint islands and source identity. Tile spacing is descriptive. Cancel discards local edits. A correction references the parent revision, so its ancestry survives removal of the media. The older direct publication request remains valid.

**D2.** [CameraAlignment](../frontend/src/activity/CameraAlignment.tsx) loads a calibrated overhead image on demand. Convert image coordinates to local metres with the crop origin and pixels per metre. The [fit](../src/domain/registration.py) uses centred correspondences. It rejects singular and reflected fits and preserves scale. Inspect individual residuals in millimetres, the ratio of map spread to source spread and the inverse overlay on the camera. An independent check cannot affect the transform. A large residual is a reason to revisit calibration or skip confirmation.

The [service](../src/web/services/registrations.py) requires the current Session pin and an active source link. Recheck calibration, file size, modification time, source interval, lens, applicable floor data and projection identity. A source stamp cannot detect a replacement that preserves both size and timestamp. A stale record stays in history but supplies no current overlay. A changed revision requires separate registration. The original timing, exported measurements and local replay never read a registration.

Use `GET /api/track-library/registrations/{session_id}/{revision_id}/{video_id}` to reopen. Submit pairs to `POST` on the same path with `/preview` appended. Confirmation posts to the original path and recomputes the transform on the server. Include the previous record ID or null. The [catalogue](../src/web/services/track_library.py) appends only if that ID still matches. Older libraries acquire the table on a write. Store the reference frame, link, asset, interval, input keys, pairs, transform, errors and anchor hull. This hull describes the spread of fit points. It does not prove accuracy or complete coverage.

**D4a.** Compare each revision and the optional Session reference. The [geometry matcher](../src/domain/layout_match.py) checks corner order and islands in metres. The [visual matcher](../src/core/track_features.py) stores SIFT descriptors from a rectified frame and requires mutual matches. A single frame can contain moving objects or unrelated room details. Inspect the floor before accepting.

**D4b.** Estimate rotation and translation at fixed scale. A visual proposal needs at least seven matches, 40 percent support and a hull of at least 0.4 square metres. Reject competing poses, scale disagreement above four percent, median error above 65 mm or any retained error above 150 mm. These are screening heuristics. A score gap below 0.08 blocks confirmation. Check points excluded from the final fit also participated in consensus. Only external labels provide a separate evaluation.

**D4c.** The [review service](../src/web/services/track_recognition.py) rechecks the query, reference and catalogue before recording a decision. The owner database adds `floor_references` and `match_decisions`. Published maps retain descriptors when available. A Session reference can be replaced after its source expires. Confirmation against a revision appends a registration. A Session match retains its pose in the decision. Live setup can transfer a visible line after review. D5 recovery and D6 comparison remain separate. Follow the [practice guide](Practice.md#recognize-a-track).

## Existing projection and analysis

* [Grid detection](../src/core/grid_detection.py) assigns local tile indices. [Tile fitting](../src/core/tile_fit.py) and [floor projection](../src/core/bird.py) currently use a tile spacing of 0.5 metres. The same local index can refer to different physical intersections in another recording.
* [TrackPlane](../src/core/bird.py) accounts for camera motion within a recording. Its world coordinates are local to that calibration. An overhead image crop can move independently.
* [Track limits](../src/core/track_limits.py) detects an outer mat boundary. [DriveMask](../src/core/drivable.py) supports excluded islands. [Virtual Circuit](../frontend/src/replay/circuit.ts) reconstructs rails for display and can infer edges. Rendered edges need review before they can become measured geometry.
* [Race analysis](../src/analysis/metrics.py) builds a distance reference from an eligible fast lap in that result. Equal sample indices from two recordings need not describe the same physical location.

These modules support a first prototype. They do not yet establish that two recordings agree in position, direction or distance.

## Creating and managing a map

1. Create a **Track** for the venue. Choose an existing **Layout** or start a draft for the physical course. Record the surface and known dimensions when available. Keep vehicle classes in the activity.
2. Select a clear source view. Begin with a calibrated recording or a reference photo. Retain source identity, the frame and the measurements used for scale. A drawing with unknown scale can be a draft background. It cannot establish metric accuracy.
3. Define a stable origin, axes, handedness and units in metres. Choose recognizable physical landmarks spread across the course. Store map geometry as points, polylines and polygons. Retain boundaries, barriers, islands and visible gaps. Mark inferred, measured and manually corrected geometry separately.
4. Review the overlay and correct the draft. Check that the lane is continuous, the boundary is valid and the timing line crosses the intended lane. Allow incomplete maps. Record the area actually covered. Publish an immutable **Layout Revision** once the geometry has been checked.
5. Pin the chosen revision in analysis history. Give driving direction, finish line and sectors a separate **Timing Configuration**. Record the reference path version used in comparisons. The map can outlive the recording that supplied it.

For a corrected outline, publish another revision of the same Layout. For a physically rearranged course, create another Layout. Reversing direction changes the timing configuration. Moving a camera changes its registration. Renaming the venue changes no geometry. Preserve earlier analyses in every case. Retiring a map should hide it from new selections while leaving historical references readable.

### Mini Z first, other touring cars supported by design

**RCP.** An optional tile map records measured spacing, grid coordinates and shared rail edges. Use these as editing and matching aids. Resolve discrepancies with the reviewed vector geometry before publishing. Preserve the current 0.5 metre behavior for existing inputs until a separately tested change introduces other sizes.

**Carpet and asphalt.** Accept measured ground landmarks, painted lines, curb footprints and manually surveyed boundaries without grid indices. Use the same geometry and registration outputs. A wider circuit may need several views, each with its own valid region.

The first scope assumes a planar surface. Flag ramps, banking and overlapping levels that violate the assumption. Drawing import, a tile designer, physical markers and elevation models are options for later evaluation.

## Registering a new recording

Start from a Layout the driver selected. Searching an entire library for the right Layout is a separate problem. Register each view directly to one published revision. Chaining one Run through another would propagate errors.

```text
Source pixel and source frame
    Existing camera calibration and motion handling
Local floor position in metres
    Registration for this source view and Layout Revision
Shared map position in metres
    Optional projection onto a versioned reference path
Distance along the course and signed lateral offset
```

**Registration record.** Keep source Asset ID and revision, view or time interval, calibration revision, target Layout Revision, transform direction, method, matched landmarks, independent checks, valid area, status and reviewer decision. Preserve original source samples. If the camera moves beyond the existing motion model, split the view interval or invalidate the affected frames. Recheck registrations when either input revision changes.

### Manual alignment

Show the reference map beside the calibrated view. Ask for the same recognizable ground points in both views. Prefer widely separated points around the perimeter and inside the track. Leave extra locations unused during fitting for an independent check. Show the projected barriers and validation errors on top of the new view.

For two calibrated metric planes, start with rotation and translation. Investigate a scale discrepancy before allowing a scale adjustment. A second unconstrained perspective warp can conceal calibration errors. Insufficient evidence should leave the source usable for local analysis.

### Future automatic alignment

1. Extract stationary features from one or more clear frames. Mask vehicles, people and transient objects. Separate visible areas from unknown areas. Give inferred rails less weight than verified ground features.
2. Generate candidates. For a regular grid, test quarter turns and plausible row and column offsets. For any surface, use distinctive barrier junctions, boundary geometry, markings or known landmarks. Optional markers can supply identities when their positions are known.
3. Refine each candidate with robust correspondence checks. Evaluate support and conflicts only inside the visible overlap. A missing observation outside the camera view supplies no evidence of a missing rail.
4. Validate with withheld landmarks, coverage across the course, scale, orientation, local error and the gap between the best two candidates. Test an entire tile shift and a reversed or mirrored view explicitly. A symmetric grid can fit several solutions equally well.
5. Show the overlay and explain uncertainty. Let the driver select a candidate, add a landmark, start another Layout or continue without registration. Never overwrite the published map on a mismatch.

### Quality and access

* **Verified.** Independent checks support the transform for the declared region. Permit spatial comparisons within shared validated coverage.
* **Review required.** Candidates disagree or independent evidence is weak. Show the uncertain areas and ask for a distinguishing landmark.
* **Limited.** Only part of the track is reliable. Restrict overlays and measurements to validated overlap. Suppress unsupported whole lap conclusions.
* **Unregistered.** Retain ordinary replay and available timing. Do not infer spatial differences from unrelated coordinates.

A stale registration cannot authorize a new comparison. Keep its old result available with its original input versions. Human confirmation may resolve which landmark is which. It cannot supply missing measurement accuracy.

## Comparing Runs

A spatial overlay needs compatible map revisions and valid overlapping coverage. A distance comparison also needs a common reference path, direction, start and timing rules. Define longitudinal distance from the common start and signed lateral offset relative to that path. Resolve nearby parallel lanes using route order and continuity. Leave gaps when the lane is ambiguous.

Keep the driver's actual travelled distance separate from reference distance. Preserve the existing per recording calculation and exports. Geometry alignment alone does not synchronize cameras or guarantee accurate vehicle locations. Check body height and viewpoint bias separately before interpreting small changes in racing line.

## Recognition architecture

The library answers which physical course a Run may show. Registration answers where a point on that course falls. The first can be plausible while the second remains ambiguous. Never assign a venue from a matching name, mat dimensions, lap time, vehicle identity or tile count alone.

1. Keep observations per source interval. Include calibration identity, metres, visible footprint, uncertainty and how each edge was obtained. Exclude moving objects. Derived descriptors are disposable.
2. Index each immutable Layout Revision within its owner. Version the descriptor algorithm separately. Use scale aware dimensions, sorted distances among junctions, turns, island shapes and rail connectivity. Add measured tile spacing only when available. Similar outlines may share a venue or describe different courses.
3. Retrieve several candidates including plausible older revisions. Score geometric agreement over visible overlap in both directions. Penalize contradictory rails. Report support, conflicts, runner up and unknown area. Require distinctive evidence against tile offsets, reflections and rearrangements. Abstain on a tie.
4. Offer a labelled overlay for each candidate. Let the driver confirm an existing revision, draw a correction, choose another layout or skip. Never merge histories or silently change the Session pin. Preserve rejections to measure false positives.
5. Keep accepted observations and decisions in the local catalogue. Invalidate derived matches on changes to source, calibration, revision or algorithm. Rebuild the index from reviewed maps without opening original videos.

The domain owns metric geometry. The web service snapshots recording inputs and opens the owner catalogue. React owns unsaved draft state. Registration records are append only and scoped to one source and map revision. A manual decision records evidence for inspection and grants no automatic accuracy rating. Reverting the application leaves the additive records intact. Back up the Library first.

## Delivery sequence

1. **D1 · Map and editor.** Save and reopen a reviewed vector map. Prove a gridless circuit works alongside an RCP example. View old revisions after an edit. Roll back by hiding draft tools and retaining the catalogue.
2. **D2 · Manual registration.** Align two views of one course, check withheld ground points and invalidate a stale camera calibration. Demonstrate a useful fallback with no map. Roll back by disabling the transform at the comparison boundary.
3. **D3 · Benchmark.** Freeze reference cases and labels before tuning automatic acceptance. Separate tuning and evaluation captures. Record failures and uncertainty. No user data changes are needed.
4. **D4 · Assisted and automatic registration.** Start with reviewed proposals. Enable automatic acceptance only after D3 supports an agreed error budget and ambiguity policy. Roll back to manual review without removing prior registrations.
   * **D4a** Rank library candidates and measure recall, confusion between layouts at one venue and correct abstentions on unknown courses. Disable lookup independently.
   * **D4b** Estimate pose against a chosen candidate. Gate recognition and pose separately. Keep a manual override for partial views and symmetric courses.
   * **D4c** Show the reference over the rectified view, distinguish fit residuals from independent checks and require a decision. Store scoped decisions locally. Preserve the original camera space.
5. **D5 · Live recovery.** Detect a stable replacement view after a shift and prompt before resuming. Keep earlier measurements.
6. **D6 · Driving analysis.** Compare selected laps within common coverage. Check direction, timing configuration and path version before comparing sectors. Hide derived overlays on rollback.
7. **D7 · Multiple feeds.** Require measured clock drift, overlap and identity continuity before combining simultaneous observations. Preserve each original feed as the fallback.

## Frozen evaluation

[Benchmark inputs](../experiments/track_benchmark.py) define seven geometry cases. Use separate procedural scenes for development. Compare against a rectangle with one asymmetric island. The plain rectangle case uses the plain version as its target to test orientation ambiguity. Include separate quarter turn, arbitrary rotation, origin shift, duplicate layout and unknown query checks.

The external evaluation uses two preexisting calibrated views of a shared visible rail arrangement. Eight hand marked rail ends and junctions in previews of width 900 are withheld from pose fitting. The private label file digest starts with `b841d5e96226afc7`. Supply a folder with numbered overhead JPEG files and matching JSON metadata. Supply labels with query, reference, preview_width and checkpoints in query then reference order. These are visual correspondences with perspective and calibration uncertainty. They cannot certify the entire layout or true surveyed millimetres.

All seven controls passed in the initial evaluation. The two actual views yielded 26 consistent pairs out of 48. Across eight external visual checks, the median discrepancy was 23.07 mm, the 95th percentile was 55.28 mm and the maximum was 55.95 mm. This is one course. Use `read_pair`, `fingerprint`, `visual_match` and `statistics` to repeat the measurement.

## Evidence required before automatic acceptance

Capture the same physical Layout from different heights, directions, resolutions and crops. Include partial visibility, occlusion, lighting changes, repeated patterns, an almost symmetric layout and a genuinely different layout on the same floor. Include a surface without tiles. Measure independent ground locations across the map. Synthetic transformations can check coordinate conventions but cannot establish real accuracy.

Report false acceptances and false rejections, review rate, independent error in millimetres, median and 95th percentile, coverage, regional bias, scale drift and error relative to vehicle and lane width. Report sample counts. Treat ambiguous matches as a reason to abstain. The earlier 15 mm mean and 30 mm percentile examples are research hypotheses. No precision guarantee or fixed acceptance threshold has been approved.

The existing 0174, white car and Hong Kong recordings support regression of current analysis. Verify common layout, camera changes and ground truth before using any pair as registration evidence. Keep private images, footage, labels and weights outside Git.
