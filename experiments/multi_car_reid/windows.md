# Windows integration check

This check uses the Hong Kong clip credited in the project README. The original file has 1,614 frames at 1920 × 1080 and reports 60.065 fps. The test selects Green and Red only. Other cars remain in view.

## Reproduce the tracking run

1. Start with the same interval of the race, about one second before the cars move. In the first frame, select Green at (1281, 768) with a box about 67 × 43 pixels and Red at (1813, 563) with a box about 44 × 29 pixels.
2. Place the finish line from (1020, 680) to (1275, 935). Leave track limits unset. Enable bidirectional tracking and disable detector gap recovery. Keep appearance learning on where available.
3. For the smaller copy, take every second frame starting with frame zero. Resize to 1280 × 720 with bicubic interpolation, encode with x264 at CRF 15 using the veryfast preset with four threads and play at 30 fps. Scale the selection boxes and timing line by the same ratio.
4. Repeat three times with fixed boxes. Measure from submission of the tracking request through job completion. Exclude import, box selection and export. Compare lap times, observed positions and how long each gap lasts. Inspect the red car crossing the grid near frame 59 in the smaller copy.

## Results

These are median times on one Windows PC with four OpenCV threads and one OpenBLAS thread. The integrated tracker in this comparison is `2b5a830`. Results for each car repeated exactly across the three runs of each configuration.

1. **Original clip.** The previous Studio source at `ff705cf` took 8.557 seconds. The performance changes through `8cbe11f` on that same base took 9.104 seconds with appearance learning. The integrated tracker took 8.282 seconds with learning. All three configurations found the same four laps.
2. **Smaller copy.** The previous source took 3.112 seconds. It missed both green laps and followed a different red car. The performance changes alone took 3.470 seconds and reported one green lap. The integrated tracker took 3.136 seconds. Green had 782 observed frames out of 807 and Red had 801. Both cars completed two measured laps.

On the original clip Green recorded 10.267 and 11.608 seconds. Red recorded 12.924 and 10.109 seconds. On the smaller copy the corresponding times were 10.276, 11.624, 12.955 and 10.116 seconds.

## Interpretation

A fragment near the checkered line can corrupt the velocity estimate. A distant car with similar paint can also create false doubt about the current match. The integrated tracker filters those cases and lets recent color recover from a lighting change when motion and the stored paint agree.

Turning appearance learning off also preserved the four laps in this check. The active model reported zero returns of its own. These results do not isolate a gain from the embedding. Observed frames can still contain wrong identities. The comparison uses the full resolution run as a consistency check and has no independent frame labels.
