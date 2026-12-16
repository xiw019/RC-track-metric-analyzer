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
clip (median 1.6 s), but did not help in the stress test, and made JointTracker worse on one clip
(57 % to 48 %). Real failures are mostly "on the wrong thing", not "two cars exchanged". Not recommended as is.
DINOv2 features added nothing over Studio's `describe` there.

## Single car: `duo --stabilize`

Coverage over all frames, Studio against duo: IMG_0167 93.6 / 99.8, IMG_0175 99.7 (stuck on empty
floor from about frame 2890) / 99.5, IMG_0160 82.7 / 99.5, demo1 98.7 / 99.2 %.
7-15 ms per frame. Tuned on these four videos. Labels come from the same RF-DETR the engine uses.

## Other methods

- General trackers (ByteTrack, OC-SORT, BoT-SORT, C-BIoU) on Studio's foreground with the track mask:
  6-53 % correct over 2 min. The link from anonymous IDs to cars is our own simple layer, and the reference is
  TrafficTracker itself.
- SAM 2.1 tiny: about 1.8 s per frame, and it moved from a white car to a red one.
- Automatic track mask from dark mat and red rails: can cut a narrow distant lane, so use it only for global search.
- Detection is not the limit for bright cars: 96-100 % recall below 18 px. RF-DETR on crops: 84-91 %.
