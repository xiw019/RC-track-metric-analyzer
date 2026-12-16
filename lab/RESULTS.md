# Tracking lab results (exploration, not used by the app)

Nothing in `src/`, `apps/` or `frontend/` is changed. Timings are from an M4 Pro.
Coverage means "a box was reported", not "the box is right". It misled us several
times, so look at crops (`lab.sheet`, `lab.nearviews`) before trusting it.

## Multi-car: one 1080p60 race, 22 automatic starts of 15 s, 124 car tracks

| | Studio default | `mixed-learn` |
|---|---|---|
| mean coverage, all starts | 94.6 % | 98.3 % |
| the 7 starts TrafficTracker refuses | 87.4 % | 97.1 % |
| the black car (9 starts) | 80.4 % | 91.1 % |
| median ms/frame on the refused starts | 20-44 | about 4 |

- TrafficTracker measures only pixels brighter than the mat. One black car makes it
  refuse the whole group, and all cars fall back to the slower JointTracker.
- `mixed-learn` keeps bright cars in TrafficTracker and gives each dark car a `solo` lane.
- Dark lane checked by eye: 135 crops, about 6 wrong (other car, hand, spectator), 13 marked lost.
  The coverage figures of the other engines were not checked this way.
- Brightness limits (30 for selection, 40 for audit) were set on these same starts. One race, one black car.
- Still weak: 14882 car 4 (76 %, worse with learning than without) and 9688 car 5 (56 %, three cars touching).

## Why TrafficTracker is strong, and when it is not

Four 1-2 minute clips, scored after 15 s against the undisturbed run:

| | learning off | learning on (Studio default) |
|---|---|---|
| 30 fps | 90.2 % | 99.8 % |
| 20 fps | 85.9 % | 98.3 % |
| 15 fps | 12.7 % | 48.7 % |
| all cars hidden 0.25 s every 10 s | 75.6 % | 91.3 % |
| all cars hidden 2 s every 10 s | 61.1 % | 88.4 % |

At 60 fps without occlusion, motion does the work: removing the ReID gallery (with
learning off) changed nothing in five clips. When motion breaks, appearance learned during the
run decides. 15 fps stays unsolved.

## Learning identity while driving

Far views, 0.5 s tracklets, 5 cars, two clips, tested after 65 s:

| learned from | clip 1 | clip 2 |
|---|---|---|
| first second | 68.9 % | 67.9 % |
| 10 s | 94.4 % | 89.7 % |
| 60 s | 98.3 % | 96.3 % |

`identity_guard` learns this way and undoes swaps. It fixed 24 of 24 injected swaps on the held-out
clip (median 1.6 s), but did not help in the stress test. An earlier note
here said it made JointTracker worse on clip 2 (57 % to 48 %). That came only from the ambiguous car
described below; without it both runs score 51 %. Real failures are mostly "on the wrong thing", not "two cars exchanged". Not recommended as is.
DINOv2 features added nothing over Studio's `describe` there.

## Single car: `duo --stabilize`

Coverage over all frames, Studio against duo: IMG_0167 93.6 / 99.8, IMG_0175 99.7 (stuck on empty
floor from about frame 2890) / 99.5, IMG_0160 82.7 / 99.5, demo1 98.7 / 99.2 %.
7-15 ms per frame. Tuned on these four videos. Labels come from the same RF-DETR the engine uses.

## Other methods

- General trackers (ByteTrack, OC-SORT, BoT-SORT, C-BIoU) on Studio's foreground with the track mask:
  8-53 % correct over 2 min (clip 2 without its ambiguous car). The link from anonymous IDs to cars is our own simple layer, and the reference is
  TrafficTracker itself.
- Automatic track mask from dark mat and red rails: can cut a narrow distant lane, so use it only for global search.
- Detection is not the limit for bright cars: 96-100 % recall below 18 px. RF-DETR on crops: 84-91 %.

## Recent papers, tried on these videos

Clip 1 starts at frame 6000 and clip 2 at 15000. **Clip 2, car 4 is excluded:** its start box holds two
white cars, so engines may rightly follow different ones. The reference is TrafficTracker.

### Memory rules for SAM 2.1 tiny (`sam_memory`)

20 s per clip, every second frame, pretrained weights, no tuning. Share of correct samples:

| memory | source | clip 1 | clip 2 |
|---|---|---|---|
| SAM 2.1 as released | | 90.4 % | 99.9 % |
| SAMURAI, motion-aware choice and memory | arXiv 2411.11922 | 90.2 % | 99.8 % |
| DAM4SAM, distractor memory | CVPR 2025 | 84.4 % | 79.1 % |
| SAMURAI + distractor memory | idea of arXiv 2512.22624 | 74.1 % | 64.0 % |

- None beat the released memory here. The gap between SAM 2.1 and SAMURAI is too small to mean anything.
- Crops show SAM 2.1 and SAMURAI both moving from a white car to the red one in clip 1.
- About 1.5-1.8 s per frame for 5 cars on CPU when run alone, so not usable live.
- These are our ports, checked against the public code but not against the authors' published scores.
  Skipping every second frame doubles the motion per step, which may hurt the motion and memory rules.
  Two clips of one race are too few to judge the papers themselves.

### Multi-cue association (`multicue`)

Motion, enlarged-box IoU and appearance in one cost, low-score rescue and a protected appearance
memory, after the idea of arXiv 2611.00105. 2 min per clip, weights chosen on clip 1:

| | clip 1 (tuned) | clip 2, 4 cars |
|---|---|---|
| correct | 82.8 % | 99.7-99.9 % per car |

- Appearance matters most: with motion only, two of five cars in clip 1 and two of four in clip 2 are lost early.
- Low-score rescue changed nothing. Memory protection helped slightly on clip 1 and not on clip 2.
- It uses Studio's own detections and appearance vector, and it is still behind TrafficTracker on clip 1.

### What was read

| paper | read | used |
|---|---|---|
| SAMURAI 2411.11922 | method sections, config and code | ported |
| DAM4SAM | public code only | ported |
| Memory design study 2512.22624 | method sections; conclusion as a summary | hybrid idea |
| UAV multi-cue 2611.00105 | abstract only | idea only, formulas are ours |
| MoTRa, IJCAI 2026 | most of it | no: needs end-to-end training, no code found |
| PerTrack | not read, behind a login | no |
