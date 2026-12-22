# Multi-car tracking experiments

## Live storage

Run `python -m experiments.live_storage` from the repository root. A temporary library receives eight simulated hours of three cars at fifteen samples per second. Each five minute interval starts three new Stints. The experiment verifies the reopened catalogue, reads every lap page and measures summary queries. It exercises storage only and needs no camera or private video.

This directory keeps experimental tracking pipelines separate from Studio.  The shared association layer lives in `src/core/mot.py` and accepts
observations from background subtraction, a learned detector, a keypoint model,
ReID embeddings, or fiducial markers.

"Fixed camera" means fixed only within one recording.  Every uploaded recording
gets its own background model, scene ROI, and homography.  Calibration files are
keyed by video content so a calibration from a previous camera placement cannot
be silently reused.

## Fixed-camera baseline

`fixed_camera_mot.py` uses a median background, a dark-track region prior, HSV
appearance histograms, constant-velocity prediction, and global assignment.  It
is a speed baseline for fixed indoor cameras rather than the intended final
vehicle detector.

```powershell
python experiments/fixed_camera_mot.py path\to\video.mov `
  --output mot_baseline.mp4 `
  --csv mot_tracks.csv
```

Use `--no-video` to benchmark detection and association without encoding an
annotated video.

On a local test recording (262 frames, 1920x1080, 60.07 FPS), the
default pipeline processed 106 FPS including annotated MP4 output on the current
development machine.  It averaged 1.6 motion candidates per frame.

## Same-video SAM2 comparison

The existing SAM2.1 Hiera Tiny path was measured on the same 262 extracted
frames with one positive prompt and mask retention disabled:

| Pipeline | End-to-end tracking | Per-frame core | GPU allocation | Result |
| --- | ---: | ---: | ---: | --- |
| SAM2.1 Hiera Tiny | 13.39 FPS | about 21.2 FPS propagation | 3.94 GiB peak | 261/262 trajectory points |
| Selected-car hybrid | 41.4 FPS including setup and JPEG loading | 45.6 FPS tracking | none | 99.2% within 30px of SAM2; 100% within 50px |
| Fixed-camera baseline | about 85 FPS including background setup | 106 FPS including annotated MP4 encoding | none | fast, but fragmented by false motion tracks |

These are not equivalent outputs.  SAM2 produces a full object mask and is much
more reliable for the selected car in this clip.  The fixed-camera experiment
produces inexpensive motion observations and currently lacks a learned vehicle
detector and strong ReID model.  Its value is the throughput ceiling and the
detector-agnostic MOT plumbing, not current tracking quality.

## Selected-car hybrid tracker

`hybrid_selected_car.py` keeps a native-resolution CSRT tracker on the car the
user selected.  It checks each update against recent motion so a tracker that
sticks to a barrier is treated as lost.  During loss it predicts briefly, then
uses the recording's median background plus a colour descriptor of the selected
car to reacquire it.  The background is rebuilt for every recording.

```powershell
python experiments/hybrid_selected_car.py path\to\video.mov `
  --point 968,440 `
  --box-size 30,20 `
  --output hybrid_selected_car.mp4 `
  --csv hybrid_selected_car.csv
```

An exact initial box can be supplied as `--bbox 957,430,30,20`.  Use
`--reference trajectory.csv` for a repeatable pixel-error comparison and
`--no-video` for a compute-only run.

The script also accepts the extracted-frame directory used by the earlier SAM2
pipeline.  Supply its frame rate with `--fps` so an annotated video has the
correct timing.

On the same 262 extracted frames used by the SAM2 benchmark, the hybrid tracker
processed 45.6 FPS after a 0.61-second background setup, or 41.4 FPS including
setup and JPEG loading.  Against the SAM2 mask-centroid trajectory, 259/261
frames (99.2%) were within 30 pixels and all 261 reference frames were within 50
pixels.  It recovered after the foreground safety tape fully hid the car and
again after later fast turns.  Direct MOV decoding produced 98.9% within 30
pixels and 100% within 50 pixels at 46.0 FPS end to end.  These are agreements
with SAM2 rather than manually labelled ground truth, and the clip contains only
one car.

## Current limitations

- Camera micro-movement creates short false tracks along high-contrast track
  borders.  A user-defined track polygon or video stabilization should replace
  the automatic dark-region prior.
- Colour histograms provide only a weak identity feature for similar cars; a
  compact ReID embedding or visible marker is still needed for robust identity
  recovery in a multi-car race.
- A merged foreground blob cannot localize two fully overlapping cars.
- Pixel-space constant velocity is only an initial baseline.  The next tracker
  should predict position, speed, heading, and turn rate in calibrated ground
  coordinates.
- The automatic dark-region ROI is rebuilt for every video.  The production ROI
  should come from that recording's calibration or visible world markers.

## Next experiment

Validate the hybrid tracker on labelled multi-car recordings, compute motion
candidates once per frame, and let each active identity score those shared
candidates.  Then connect a lightweight RC-car keypoint detector that emits a
ground anchor, heading, bounding box, confidence, and learned appearance
embedding.  Feed those observations into the same association API and add an
offline tracklet-stitching pass for recovery after complete occlusions.

## Multi-car identity

See `multi_car_reid/README.md` for the learned appearance model of the
`perf/multi-car-tracking` branch and its measurements.
