# Timing and identity verification

The comparison starts at `12492e7`. Stage 1 (`02a3de6`) covers crossing geometry, manual car continuity, identity and feedback undo, video recovery, projection failure and storage policy. Stage 2 shares the tracking, foreground, sample conversion, encoder and asset ID paths. Live and recorded work reserve the same queue. History, online recall, photos and feedback use the same visible Runs.

## Recording checks

The local replay used temporary catalogues and the original video clocks. The automatic timing path processed every frame with photo storage, all-car admission and a finite finish from (490, 495) to (490, 715) in 1280 by 720 pixels. Recording A used the existing track polygon and B used the full frame. No video or photo was added to the repository.

| Recording | Frames | Stints | Photos | Completed laps | Undo before / after |
| --- | ---: | ---: | ---: | ---: | --- |
| A, 4wj4kQbuIjo | 901 | 11 | 11 | 16 | incomplete / restored |
| B, bsX6aDoGSkA | 1,800 | 30 | 30 | 0 | incomplete / restored |

For each recording, the sorted observed car IDs and boxes matched the baseline on every frame. Stint number assignments, start and last-seen times, close reasons, review flags and every lap record matched. Moving a non-overlapping Stint preserved its measurements. Undo restored the vehicle, review flag, training status and laps. The audit log retained both edits. B provides no positive lap-time check with this finish.

Separate manual live and offline comparisons used the same two selection boxes before and after extracting the tracker factory. A used cars 4 and 5 in frames 330 through 480. B used cars 16 and 17 in frames 650 through 800. All four result payloads matched exactly. A exercised TrafficTracker and B exercised JointTracker.

For the library suggestion check, five earlier views per car were used for training. Later crops gave 35 agreements, 5 disagreements and 18 abstentions on A, and 32 agreements, 1 disagreement and 30 abstentions on B. The reference IDs came from earlier tracking. These figures cannot establish real identity accuracy or an improvement after occlusion. A suggestion still requires user approval.

## Regression and scale checks

* `python dev.py changed` passed 424 Python tests, 100 frontend tests, the production build and both Chrome exercises. This included the disposable Windows upgrade test. Camera exercises used simulated input with real FFmpeg. No hardware endurance or macOS test was performed.
* A separate Chrome run missed the 500 ms camera retry message. The test now holds the next successful simulated response until the message appears. `python -B tests/activity_browser_fixture.py` passed again, including confirmation, drag, undo and reload.
* [Boundary tests](../tests/test_review_boundaries.py) cover crossing, manual reordering, CSV equality after failed rendering, damaged clips, retry, trash and capture admission. [Web service tests](../tests/test_web_services.py) cover concurrent scans and failure cleanup. [Identity tests](../tests/test_vehicle_library.py) check training order and stale edits.
* With one identity per Stint, Chrome counted 17 elements in the collapsed library for both 250 and 1,000 Stints, down from 72,287 at 250. The initial page requested only the summary. Opening history created zero selector options. Opening one row created 251 or 1,001 options respectively. Closing history returned to 17 elements. The expanded library still loads the full visible history and can run ReID on pending photos.

Local replay scripts and outputs are in the ignored `local_data` directory. The recording probes are `revtrial.py`, `revfactory.py` and `holdfeedback.py`. The scale probe is `revdom.py` with `STINT_COUNT` set to 250 or 1000. For recovery stop capture, back up the entire closed library, and revert the two stages in reverse order. Keep the original video files and the database.
