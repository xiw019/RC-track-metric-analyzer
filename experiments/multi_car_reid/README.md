# Multi-car identity: learned appearance with motion

This report gives the method and the results of the `perf/multi-car-tracking`
branch. The branch starts from RC Track Studio 0.3.5 (commit `2da563b`). Versions
0.3.4 and 0.3.5 do not change the tracker, so the 0.3.3 results below apply
to them too.

The goal is to keep each selected car on its own identity when cars come
near each other, when one car hides another, and when a car goes out of view
and comes back. A track can show no position for some frames. A track must
not continue on a different car.

## Terms

| Term | Meaning in this report |
| --- | --- |
| Selected car | A car that the user marks with a box in the first frame |
| Region | One foreground body from background subtraction in one frame |
| Tracklet | A short chain of regions that can only be one car |
| Appearance model | The small network that this branch trains for each recording |
| Wrong frame | A frame where a track is on a car that is not its selected car |
| Precision | Correct frames divided by correct frames plus wrong frames |
| Recall | Correct frames divided by the frames where the selected car is visible |

## Summary of results

Test clip: `hk2023/628.mp4`, 808 frames, 1280x720, 30 FPS, six selected
cars. A second copy of the clip was made at 1920x1080 with bicubic upscale.
"Bidirectional" is the existing backward refinement pass of the Studio API.

| Version | Clip | Bidirectional | Precision | Recall | Wrong frames | Time (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 0.3.2 | 720p | on | .811 | .376 | 374 | 5.2 |
| 0.3.3 | 720p | on | .811 | .376 | 374 | 4.4 |
| 0.3.2 | 1080p | on | .9956 | .853 | 16 | 10.9 |
| 0.3.3 | 1080p | on | .9956 | .853 | 16 | 9.7 |
| This branch, first version | 720p | off | .9967 | .984 | 14 | 5.7 |
| This branch, first version | 1080p | off | .9969 | .977 | 13 | 11.2 |
| This branch, current | 720p | off | .9979 | .984 | 9 | 3.9 |
| This branch, current | 1080p | off | .9969 | .977 | 13 | 7.0 |
| **This branch, current** | **720p** | **on** | **.9977** | **.997** | **10** | **4.1** |
| **This branch, current** | **1080p** | **on** | **.997** | **.997** | **13** | **7.1** |

Bidirectional refinement is on by default. On this branch it increases
recall from .984 to .997 at 720p and from .977 to .997 at 1080p. Precision
does not change, and the refinement adds only 0.1 s to 0.4 s.

The time is the full API job time from one run, so it changes by
approximately 0.5 s between runs. Without bidirectional refinement, 0.3.3
needs 4.1 s on the 720p clip and 8.4 s on the 1080p clip.

The tracker alone, without decode, gives more stable times. Each value is
the minimum of five runs, with the process on 8 CPU cores and no GPU:

| Version | 720p (s) | 1080p (s) |
| --- | ---: | ---: |
| 0.3.3 | 2.90 | 5.04 |
| This branch, current | 3.13 | 4.68 |

At 720p, 0.3.3 does less work because it loses most cars early. Thus the
720p times do not compare the same work.

At 720p, 0.3.3 loses the identity of most cars. Its gates are set for 1080p,
and the clip is 720p at 30 FPS. This branch scales the gates to the width
and the frame rate of the recording, so the two copies of the clip give
almost the same result.

### 60 FPS path

The target recordings are 1080p at 60 FPS. At 60 FPS the tracker uses its
gates with no frame-rate scaling. To test this path, a 60 FPS copy of the
1080p clip was made with motion-compensated frame interpolation in ffmpeg
(`minterpolate`, 1613 frames). Only the even frames, which are the original
frames, were scored against the GT. Bidirectional refinement was on.

| Version | Precision | Recall | Wrong frames | Time (s) |
| --- | ---: | ---: | ---: | ---: |
| 0.3.3 | .9681 | .832 | 117 | 15.7 |
| This branch | .9954 | .974 | 19 | 13.2 |

On the same input, this branch is more accurate and faster. Most of the
recall loss is one gap of the white car (original frames 74 to 150). The
interpolated frames show fast cars as faint double images. At that time the
white car also crosses the white line at the track edge, so its body breaks
up. A real 60 FPS camera does not make double images. Thus this result does
not show the accuracy on real 60 FPS recordings. The parameters were not
changed for interpolation artifacts.

## Method

### Learned appearance for each recording

Each recording gets its own appearance model. The model has no labels and
no stored weights. It learns from constraints that the video itself gives:

- Two views from one tracklet show the same car.
- Two tracklets in the same frame show different cars.
- Pairs with no constraint do not count in the loss.

The input is the existing handcrafted `describe()` vector from
`src/core/reid.py` (509 values: color histograms and shape). A two-layer
numpy network (509 → 128 → 32) maps it to a unit embedding. The loss is
InfoNCE with temperature 0.1. The code is in `src/core/appearance.py`.

The tracker collects tracklets during the normal tracking pass, so learning
needs no second decode of the video. The model is trained at 5 s and again
at 40 s of video. Each training run takes one to three seconds on the CPU.

A self-check refuses a model that does not separate its own constraints. On
a refused model, the tracker uses motion and the color anchor only:

- At least 90 % of tracklets must match their own second half at 0.75 or more.
- At most 2 % of same-frame tracklet pairs can score 0.75 or more.

### How the tracker uses the model

| Situation | Rule |
| --- | --- |
| Normal frame | A view with a similarity of less than 0.6 to the car memory does not go into the memory. |
| Car comes back after a loss | A new chain of at least 4 views must score 0.75 or more against the car, and 0.1 more than against all other selected cars. The chain must start after the last frame of the car. Color, size, and reach must also agree. |
| Return through the existing gallery | The appearance model must also give this car the highest score, at 0.6 or more. |
| Two cars touch (merge) | The car learns no identity while merged. At the split, the car takes a part only on clear color or appearance evidence. If no part is clear after 6 frames, the car becomes lost and is blocked for 1 s. |
| Near a rival car | If two selected cars want the same region and the evidence is not clear, both cars abstain. |

When a car comes back on appearance, the earlier frames of the accepted
chain are written back into the track. Thus the track does not have a gap
for the frames that the chain needed.

### Turned-over cars

Every body gets a short, unambiguous chain. While a car is missing, it
cannot continue on a body whose chain was already a separate body at the
last frame that the car was seen. That body is a different car. A car that
comes back from behind something starts a new chain, so this rule does not
stop it.

The unit test `FlipTests` makes a car turn over in place: its shape, angle
and visible paint change for 11 frames. At the same time, a second car
drives past at 20 px. Without this rule, the track moves to the second car
when it has the same paint, and stays on it. With this rule, the track has
no wrong frames, and it continues on the correct car after it lands. On the
720p test clip, the rule also decreases the wrong frames from 14 to 9.

#### Motion continuity through a contact

A stress test (`flip_stress.py`, unit test `FlipStressTests`) makes 60
random scenes. In each scene, one car turns over in place for 6 to 20
frames. A car of the same or a near paint passes it at 12 to 35 px. Two
other cars drive far away. The first rule did not stop all errors. When the
paint of the turned-over car changes, its paint no longer identifies it,
and the passing car looks more like it. Two errors occurred:

- The merge rules took the part of the contact that had the expected paint. That part was the passing car.
- The contact ended the chain of the passing car. After the contact it started a new chain, so the first rule took it for a new body.

The second rule uses motion continuity, a traditional computer-vision cue.
Body chains of the last 0.2 s stay available, also when they ended in a
contact. If a chain was a separate body beside the car in the frames in
which the car was seen, a region where that chain is expected is that body.
This applies only if the region is nearer to that position than to the
predicted position of the car. The same check applies to a return on
appearance.

These chains are not used:

- Chains of one or two frames: they have no reliable motion.
- Chains that a selected car was on in the last 0.2 s. The assignment already keeps selected cars apart. At the hairpin a selected car slows down quickly, and a straight prediction of its old chain moved the white car to the blue car's position. With these chains included, 575 frames were wrong on the 720p clip.

| Version | Scenes | Wrong frames | Scenes with a wrong frame | Track on the correct car after landing |
| --- | ---: | ---: | ---: | ---: |
| 0.3.5 | 45 | 603 | 28 | 21 |
| This branch before the flip rules | 45 | 588 | 28 | 19 |
| With the first rule | 45 | 198 | 11 | 36 |
| With both rules | 45 | 1 | 1 | 45 |

On the test clip, the second rule does not change the results by more than
one frame. 720p: precision .9979, recall .996, 9 wrong frames. 1080p:
precision .997, recall .997, 13 wrong frames.

### One chain layer per frame

The tracker links the bodies of each frame into short, unambiguous chains
one time. Three parts use these chains:

- The rule for turned-over cars.
- The appearance learner. Its tracklets are the parts of body chains in which every region is a clear, unsplit body.
- The return on appearance. Its candidates are the parts of body chains in which the body is free.

Before, each part linked the same regions again. The identity results did
not change by more than one frame.

### Speed

The software must operate on a computer with no GPU. All of the changes
below are for the CPU:

- The background step reads its nine frames in one forward pass with `grab()`. Before, each frame opened the video again and decoded from the preceding key frame. At 1080p this step goes from 1.23 s to 0.43 s, with the same frames.
- Region color and contrast come from `cv2.mean` with a mask. The values are the same to 1e-13. Region extraction is 38 % faster.
- Regions that no car can take are not given to the Hungarian step.
- A body chain that can be a returning car is embedded only when a missing car passes the time, paint, size and reach checks. The crops of the frames where the chain was seen are kept for this.
- The foreground images and the regions of a frame use no tracker state. The decode thread reads ahead, and a second thread prepares the regions of the next frames while the tracker works on the current frame. The tracks are byte-identical.
- The `describe()` color histogram makes its eight corner weights as an outer product. The output is bit-identical and 37 % faster.
- The cost matrix checks the scale and contrast limits for all pairs with numpy. `cost()` runs only for the other pairs.
- The self-check of the appearance model runs every 200 training steps, not every 300. On the test clip the first check already passes, so training stops 100 steps earlier (approximately 0.17 s). The results are the same. A check every 100 steps stopped too early: the weaker model decreased the 720p recall from .996 to .952.
- The tracker gets the length of the range. It does no fit after the last frame and stops the appearance learner after the last fit that it can do. On the 27 s test clip the 40 s fit cannot occur. Before this change, the learner kept crops for that fit for 0.07 s. For a range shorter than 5 s the tracker makes no learner. The tracks are identical at 720p and 1080p.

A CUDA version of the foreground step was also made with torch. Its output
was identical to OpenCV, but it was not faster than the CPU pipeline. The
Python association in the main thread is the limit, and a GPU cannot do that
work. Thus the CUDA version is not in the branch. The GPU stays in use for
the RF-DETR path.

- Each region keeps its `describe()` vector and its embedding, so the tracker calculates each value one time only.
- Tracklet linking is vectorized with numpy.
- The 8-corner color histogram in `describe()` is vectorized. The maximum difference from the old code is 9e-8.

### Changes that were tested and not kept

| Change | Result | Reason not kept |
| --- | --- | --- |
| Foreground step on the GPU (torch, CUDA) | Output identical to OpenCV | Not faster than the CPU pipeline. The Python association in the main thread is the limit. |
| Two threads for the foreground step | Slower at 720p on 8 cores | The Python loop in the region step competes with the main thread. One thread is kept. |
| Remove the kernel ridge gallery when the appearance model is available | Not done | The gallery itself is cheap. Its cost is the `describe()` vectors, which the appearance model also needs. |
| Train the appearance model in a background thread, and use it 3 s of video later | 1080p recall .997 → .979, no time gain | The model must be in use early. Training takes approximately 0.7 s per recording. |
| Same, with the snapshot at 2 s | 720p recall .893 | Too few tracklets at 2 s. |

At 720p the tracker is approximately 0.23 s slower than 0.3.3. Most of this
time is the appearance learner, which costs approximately 0.7 s for one
recording and does not increase with the length of the recording after 40 s.
In return, the 720p recall goes from .376 to .997.

## Comparison of appearance features

Before the tracker work, five feature types were compared on the same clip.
The GT labels were used only to score. "Pair AUC" is the probability that
two tracklets of one car score higher than two tracklets of different
cars. "Online links" starts from the first tracklet of each selected car.
It walks forward in time and links a tracklet only with a margin of 0.1.

| Feature | Pair AUC | Online links (right / wrong) | Training time |
| --- | ---: | --- | --- |
| `describe()`, no training | .909 | not measured | none |
| RF-DETR backbone, frozen | about .53 | not measured | none |
| RF-DETR query features + trained head | about .80 | not measured | not measured |
| RF-DETR ROI features + trained head | about .86 | not measured | not measured |
| LDA on `describe()` | .97 | not measured | under 1 s |
| Small CNN on pixel crops | .98 to .99 | changes with the seed | 156 s on 4 threads |
| **MLP on `describe()` (selected)** | **1.000** | **57 to 58 / 0** | **approximately 3 s** |

The RF-DETR features are trained for object detection, not for the
difference between two cars of one model. The small CNN separates the cars,
but it is slow on the CPU and its result changes with the random seed. The
MLP on the handcrafted vector is the most accurate and the fastest. It also
combines a traditional computer-vision feature with a learned model.

Temporal holdout: the MLP was trained on tracklets that start in the first
200 frames only. It then linked 40 of the later, unseen tracklets
correctly and 1 incorrectly.

## Robustness

The time of the first training run was changed to make the model weaker.
"No model" turns the appearance model off.

| Training | 720p wrong frames | 720p recall | 1080p wrong frames | 1080p recall |
| --- | ---: | ---: | ---: | ---: |
| No model | 15 | .685 | 13 | .862 |
| First fit at 3 s | 14 | .971 | 13 | .977 |
| First fit at 5 s (default) | 14 | .984 | 13 | .977 |
| First fit at 10 s | 23 | .966 | 13 | .945 |

The number of wrong frames stays low without the model. The model mostly
increases recall: it lets a lost car come back on its appearance.

## Remaining errors

The 13 to 14 wrong frames are in three groups:

- White car, frame 453: 7 frames. White and blue are one region at the hairpin. The position is physically correct, but the evaluation gives the frames to blue.
- Red and blue: 3 to 5 frames at a close pass.
- Blue: single frames of contact with another car.

## Limits

- One clip only. The 1080p clip is an upscale of the 720p clip, and the 60 FPS clip is interpolated from it. A real 1080p 60 FPS recording is necessary to measure the real target case.
- The clip has no car that turns over. The results for that case come from synthetic scenes only (`FlipTests`, `FlipStressTests`). Real cars that turn over also slide, bounce and leave the track, which the synthetic scenes do not show.
- The appearance model needs at least 8 tracklets and 20 same-frame pairs. A recording with one or two cars does not give enough constraints, and the tracker then uses motion and the color anchor only.

## How to repeat the measurement

The evaluation tools are not in this repository, because they need the
test video and labelled tracklets. The procedure is:

1. Start the Studio API with `fastapi.testclient`.
2. Upload the clip, and send the six selected boxes from frame 0 to `POST /api/videos/{id}/track` with `rf_detr=false`.
3. Get the tracks from `GET /api/videos/{id}/results`.
4. For each observed sample, find the labelled region within `max(6, 0.7 × size)` pixels. Count the sample as correct if the label is the selected car. Count it as wrong if the label is a different car.
5. Run the unit tests with `python -m pytest tests --ignore=tests/test_ui_workflow.py`.

The `learn_appearance` field of the track request turns the appearance model
on or off. The default is on.
