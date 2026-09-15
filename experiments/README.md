# Multi-car tracking experiments

This directory keeps experimental tracking pipelines separate from the current
SAM2 UI.  The shared association layer lives in `src/core/mot.py` and accepts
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

On the repository sample `IMG_5493.MOV` (262 frames, 1920x1080, 60.07 FPS), the
default pipeline processed 106 FPS including annotated MP4 output on the current
development machine.  It averaged 1.6 motion candidates per frame.

## Same-video SAM2 comparison

The existing SAM2.1 Hiera Tiny path was measured on the same 262 extracted
frames with one positive prompt and mask retention disabled:

| Pipeline | End-to-end tracking | Per-frame core | GPU allocation | Result |
| --- | ---: | ---: | ---: | --- |
| SAM2.1 Hiera Tiny | 12.96 FPS | about 21.8 FPS propagation | 3.94 GiB peak | 261/262 trajectory points |
| Fixed-camera baseline | about 85 FPS including background setup | 106 FPS including annotated MP4 encoding | none | fast, but fragmented by false motion tracks |

These are not equivalent outputs.  SAM2 produces a full object mask and is much
more reliable for the selected car in this clip.  The fixed-camera experiment
produces inexpensive motion observations and currently lacks a learned vehicle
detector and strong ReID model.  Its value is the throughput ceiling and the
detector-agnostic MOT plumbing, not current tracking quality.

## Current limitations

- Camera micro-movement creates short false tracks along high-contrast track
  borders.  A user-defined track polygon or video stabilization should replace
  the automatic dark-region prior.
- Colour histograms provide only a weak identity feature for similar cars.
- A merged foreground blob cannot localize two fully overlapping cars.
- Pixel-space constant velocity is only an initial baseline.  The next tracker
  should predict position, speed, heading, and turn rate in calibrated ground
  coordinates.
- The automatic dark-region ROI is rebuilt for every video.  The production ROI
  should come from that recording's calibration or visible world markers.

## Next experiment

Connect a lightweight RC-car keypoint detector that emits a ground anchor,
heading, bounding box, confidence, and learned appearance embedding.  Feed those
observations into the same association API, then add an offline tracklet-stitching
pass for recovery after complete occlusions.
