# Multi-car identity: learned appearance with motion

This report gives the method and the results of the `perf/multi-car-tracking`
branch. The branch starts from RC Track Studio 0.3.3 (commit `0f82e08`).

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
| This branch | 720p | off | .9967 | .984 | 14 | 5.7 |
| This branch | 1080p | off | .9969 | .977 | 13 | 11.2 |

Without bidirectional refinement, 0.3.3 needs 4.1 s on the 720p clip and
8.4 s on the 1080p clip. Thus, at 720p, this branch adds approximately 1.6 s.
On this branch, the bidirectional pass adds 0.4 s to 0.6 s. The table gives
this branch without the bidirectional pass.

At 720p, 0.3.3 loses the identity of most cars. Its gates are set for 1080p,
and the clip is 720p at 30 FPS. This branch scales the gates to the width
and the frame rate of the recording, so the two copies of the clip give
almost the same result.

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

### Speed

Three changes decrease the time of the tracker:

- Each region keeps its `describe()` vector and its embedding, so the tracker calculates each value one time only.
- Tracklet linking is vectorized with numpy.
- The 8-corner color histogram in `describe()` is vectorized. The maximum difference from the old code is 9e-8.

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

- One clip only. The 1080p clip is an upscale of the 720p clip, not a real 1080p recording. A 1080p 60 FPS source recording is necessary to measure the real target case.
- The clip has no car that turns over. The memory guard and the merge rules can apply to a car that turns over, but no result for that case is available.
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
