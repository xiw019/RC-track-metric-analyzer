# RC Track Studio

Organize practice and race days by Session. Add a Run for each outing and use a fixed camera recording to measure lap times, racing lines and telemetry for up to six RC cars. Compare two laps at the same place on the track and replay the corner where the gap changed. Studio runs locally without a transponder or cloud account.

[Windows x64 installer · 0.6.0](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.6.0/RC-Track-Studio-0.6.0-Windows-x64-Setup.exe) · [Mac with Apple silicon · 0.6.2](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.6.2-macos/RC-Track-Studio-0.6.2-macOS-arm64.dmg) · [Release history](https://github.com/xiw019/RC-track-metric-analyzer/releases)

[Time your first lap](#time-your-first-lap) · [Compare two laps](docs/Replay.md) · [Save and export](#keep-your-results) · [Troubleshooting](#troubleshooting) · [Build from source](docs/Development.md)

**Green was 0.320 s ahead after two sectors. How did Red finish 0.075 s faster?**

[![Lap Analysis compares Green lap 1 with Red lap 2. The cameras show each car at 16.9 m, with racing lines, sector times and the gap below.](docs/showcase/LapAnalysis.png)](docs/Replay.md#2-find-the-swing)

[Follow the Hong Kong race example](docs/Replay.md) using the screenshots alone. Footage by [M.A.R.A Auto](https://www.youtube.com/watch?v=twyn-rsIvxg&t=26s).

<a id="what-can-i-measure"></a>

## Start here

**New in Mac 0.6.2** · The racing line shows where each lap brakes, from yellow to red by strength. The map, G meter and **Lap Analysis** stay when one of several cars has no complete lap. The progress bar no longer moves back. Lights, windows and people above the track are no longer offered as cars. Live Runs have the sectors, G and ideal lap of a recording. **Lap Analysis** compares laps by distance on the drawn track for both, without the video. Studio no longer accepts a floor scale that does not fit the picture. It opens the library of 0.6.0. Sessions from 0.5.0 and earlier do not appear in it.

**New in Windows 0.6.0** · The rebuilt application, with the distance comparison for Live and recorded laps. It does not read a library of an earlier version.

**Before upgrading** · Back up the Library and keep a copy of your old application. Studio creates a new catalogue and leaves earlier Sessions in the previous database. This unsigned desktop launcher was blocked by Windows Application Control on the development PC. Keep your existing installation if your device requires signed software.

**Camera alignment** · Moved the camera? Choose **Identify track** in a Session or check the suggested match during live setup. [Compare the views](docs/Practice.md#recognize-a-track) before confirming. Your recordings and completed laps stay intact.

**Live timing** · Choose **Live run** in a Session. Frame the whole circuit and confirm detection. Time all cars automatically or only the cars you select. Keep watching the camera as you compare completed laps. **End run** preserves the results. Reopen **Run data** from the Run list or from a recording report. [Live timing](docs/Practice.md#automatic-practice-timing) is experimental and uses the CPU.

**Track library** · Edit a metric map, pin a revision to a Session and [register calibrated cameras](docs/ActivityWorkspace.md) against that map using landmarks. Review each alignment before using it.

**Manual recording** · Select **Manual recording**, choose **Open camera** and press **Start recording** when ready. Choose **Stop and save run** to add the video to the Session, then track the saved Run for lap times. [Camera setup and troubleshooting](docs/Practice.md#record-with-a-windows-camera).

**Start with a file** · Drop one video on the Session list or choose **New session from video**. Studio creates a dated Session, adds **Run 1** and opens setup. Rename the Session and add your track when ready.

For another outing, drop the next video on the open Session or choose **Add run from video**. Studio saves the Run and its recording together. Choose **Back to runs** to return to the list.

To remove a Run or Session, select the bin beside **Edit run** or **Edit session** and confirm. Use **Undo** immediately or **Trash → Restore** later. Original recordings and analysis files stay on disk. [How to restore a Session](docs/ActivityWorkspace.md#delete-and-restore).

Planning a day at the track? Choose **New session**, then **New run** for each outing. Use **Link video** inside a Run to add a recording or a frame range. Choose **Open report** on the same Run to revisit its results. [Try a practice day](docs/ActivityWorkspace.md#a-thursday-at-a-track).

Use **Track library** to publish a layout from calibrated Track Limits. Select a revision when editing the Session. Each Run keeps its own results. Camera alignment across Runs is still planned.

**Upgrading from 0.4.8** · Existing linked Runs stay available. Choose **Link video** to reuse an older recording and track it in the Run. Studio leaves older recording results and ZIP files on disk. Review historical archives in 0.4.8 before upgrading.

**Windows 0.6.0 and Mac 0.6.2** · In **Run overview**, choose **All cars** to compare lap times, speed and distance. Watch the G circle in **Current cars** to see how the driver feels each turn. The screenshots below show Studio 0.4.7. Use the language button to switch between English and Simplified Chinese.

[Windows release notes](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.6.0) · [Mac release notes](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.6.2-macos) · [System architecture](docs/Architecture.md)

## Review a session

Studio has two analysis tabs. Screenshots from earlier versions show **Report**, **Track Metric** and **Telemetry** as separate views.

![Report ranks Red first at 10.123 s. Green has the faster ideal lap at 10.010 s.](docs/showcase/SessionReport.png)

| Question | Open | Try this |
| --- | --- | --- |
| Who set the fastest lap? | **Run overview** | Compare **Best lap** in **Track metrics**, then select a lap in **Lap times** to replay it. |
| Did the tracker stay on the right car? | **Run overview** | Watch the tracking boxes through a close pass. Match the car to the overhead view. |
| Where did I gain or lose time? | **Lap Analysis** | Pick a lap and a **Reference**. Select a sector, then drag across the gap chart. |
| Did I slow down before the apex? | **Lap Analysis** | Choose a corner and follow speed, acceleration and lateral G through the turn. |
| How close was I to my best possible lap? | **Run overview** | Compare the best lap with **Sector potential**. The ideal lap combines best splits from different passes. |

With only one lap or incomplete distance data, Studio keeps the recording timeline and available lap times. **Lap Analysis** requires two comparable laps. Use **Track setup**, **Finish line** and **Tracking** in the header to edit the Run and **Export** to save its data. Press **Esc** while reviewing a recording to return to **Sessions**.

[Windows setup and NVIDIA support](#install-on-windows) · [Mac setup](#install-on-macos) · [How measurements work](docs/Reference.md)

## Time your first lap

![The five steps in Studio. A driver aligns a tile corner, checks two cars and the finish line, then follows a dot along the speed chart.](docs/showcase/Guide.gif)

### 1. Film three passes

Mount a phone sideways above the barriers. Frame the whole circuit, including the seams at the far end. Keep the camera still and record past the third crossing of the same straight. The first pass starts the clock. The next two give you a pair of laps to compare.

Choose **New session from video** or drop a file on the Session list. MP4, MOV, AVI, MKV and WebM files up to 512 MB are supported. If the file is larger, export a shorter clip before import.

### 2. Check the automatic map

| Find the tile corners | Verify the same tile from above |
| --- | --- |
| ![Detected seam crossings with a blue point to adjust](docs/lessons/Scale.png) | ![The same tile becomes a square in the overhead grid](docs/showcase/Overhead.png) |

Open **Track setup** to revisit the map. In the editor, **RCP Tile Detection** finds corners, sets the floor scale and builds the overhead view. Check one tile close to the camera and one far away. Each square should cover one 50 cm tile. If both match, choose **Looks right, choose cars**. Otherwise drag a mark onto the right corner and choose **Save grid**. Use **Adjust the grid** for manual setup. Press Esc to cancel a drag.

If Studio cannot find the grid, mark a rectangle clockwise from the top left. Four tiles across and three down measure 2 m by 1.5 m. For a different surface, choose **Enter a size** and enter measured dimensions in meters. **Skip, laps only** lets you time a fixed camera clip without speed readings.

### 3. Pick a short interval and name the cars

For a five minute recording, start with 30 seconds. In **Cars**, pause when the cars are separate and select **30 s** under **Analysis range**. Extend the interval until it contains enough passes. Use **Preview range** before selecting cars. Open **Tracking** to revisit car selection later.

| In the player | Action |
| --- | --- |
| **I** and **O** | Set the first and last frames of the interval, both included |
| **Space** | Play or pause |
| **←** and **→** | Move one frame at a time while the player has focus |
| **Full video** | Reset the range |

![White and Red have solid boxes. The purple car in the dashed box remains outside the selection.](docs/lessons/Cars.png)

Select **Find cars** if you need another scan. Choose **Follow this car** for each car you want. Name the two selected cars **White** and **Red** in this example. For a missed car, choose **Add manually** and draw a tight box. Check that the button says **Follow 2 cars**, then press it. Changing the start clears the selection.

### 4. Draw the finish line across one lane

![Endpoints A and B span one lane on the near straight](docs/lessons/Finish.png)

With a map, select **Place the line** while Studio follows the cars. Drag from A to B across one clear straight as shown above. Keep the endpoints out of the next lane. Choose **Save finish line**.

Already reviewing results? Choose **Finish line** in the analysis header. Without a scale, use the camera view. Saving a new line recalculates all cars from the recorded paths, so you can try a different location without running detection again.

### 5. Review a lap

In **Run overview**, press **Play** to watch the recording. Click a row to open **Lap Analysis** for that lap. Check several rows and select **Compare laps** to overlay them. **Bird’s eye view** follows the current lap and colors the path by speed. **Acceleration** shows the selected car’s best lap, with green for acceleration, cyan for steady speed and red for slowing. Check each legend before comparing colors.

[Follow all five steps with illustrations](docs/Practice.md) · [Check a missing or estimated lap](docs/Reference.md#why-a-lap-can-have-a-time-and-no-speed)

## Where did Green lose the lap?

In **Lap Analysis**, select **Green L1** and set **Reference** to **Red L2**. Green gained 0.161 s in S1 and 0.159 s in S2. Red took back **0.395 s** in S3 and finished **0.075 s** faster. Select **S3** and replay the exit. Check both cameras for traffic before deciding what to change.

[Work through the sector times](docs/Replay.md#2-find-the-swing) · [Compare the two finish lines](docs/Replay.md#why-the-two-examples-give-different-gaps)

## Read the car in motion

![Telemetry at 16.9 m shows Green at 14.9 km/h with a time gap of minus 0.266 s.](docs/showcase/DistanceTelemetry.png)

In **Lap Analysis**, drag the chart to **16.9 m** and enable **Lat G** and **Long G**. Green is 0.266 s ahead here. Its lateral acceleration is −1.46 g while its longitudinal acceleration is only 0.11 g. The car is changing direction quickly with little change in speed.

The traces come from the video. Slowing can reflect braking, coasting or turning. [Read the G values](docs/Reference.md#lateral-and-longitudinal-g) or [check a braking point](docs/Replay.md#3-check-the-braking-points).

## Follow cars through traffic

Studio uses [RF-DETR](https://github.com/roboflow/rf-detr) for car detection and gap review. During tracking, motion and paint help keep each name on its car. For similar liveries, start with a clear view of both vehicles and use more than five seconds of footage.

![Car tracking settings for processing, gap recovery and learning the appearance of similar cars](docs/showcase/Tracking.png)

1. From the analysis workspace, choose **Tracking**. In **Settings**, enable **Find cars again after a gap** to search after an obstruction. **Double-check gaps** follows the missing section from both directions.
2. **Tell similar cars apart** learns from clear views in this clip. Similar paint, contact and long obstructions can still cause a swap.
3. Watch both cars in **Run overview** through the first close pass. Choose **Tracking**. Under **Saved tracking**, use the arrows to visit each gap. **Reselect car** corrects the car from that frame and **Scan gaps** searches the missed frames again. A short list of gaps cannot confirm identity.

[Review uncertain matches and estimated crossings](docs/Reference.md#tracking-gaps) · [Check the floor scale and exclude areas outside the track](docs/Reference.md#check-the-floor-scale)

## Keep your results

**To revisit a run**, choose **Open report** in the Session. Keep the original video for playback. Export measurements before tracking again if you want a separate copy. Quit Studio and copy the whole library when making a backup.

**To share data**, open the Run and choose **Export** in the analysis header. These exports use km/h even if you display mph.

| What you need | Where to find it |
| --- | --- |
| Times for every car | **Export → Lap times** for CSV |
| Every frame | **Export → Frame data** for CSV |
| Full results | **Export → Full analysis** for JSON |

[Read a sample export](docs/Replay.md#read-a-sample-export) · [Field definitions and measurement limits](docs/Reference.md#speed-and-acceleration)

## Install on Windows

Use Windows 10 or 11 on an x64 PC with .NET Framework 4.8 and Microsoft Edge WebView2. Close Studio before upgrading. The [installer](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.6.0/RC-Track-Studio-0.6.0-Windows-x64-Setup.exe) is unsigned. Compare its SHA256 digest with the [published checksum](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.6.0/SHA256SUMS.txt).

* **CPU.** The installer includes the detector, Python, ONNX Runtime, OpenCV and FFmpeg. No separate developer tools are needed.
* **NVIDIA.** Select **Download NVIDIA GPU pack from GitHub** in Setup. Allow 10 GB of free space for the 3.03 GB download and extraction. If the download fails, you can continue on CPU.
* **Upgrades.** Setup updates existing shortcuts and removes older installations after the new files are in place. Original recordings remain in the library. Earlier Session databases are retained without migration. If an older copy is still open, close it and launch the new version to finish cleanup. Portable copies and folders with extra files stay in place.
* **Offline GPU setup.** Save [part 1](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.3.0/RC-Track-Studio-0.3.0-AI.zip.001) and [part 2](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.3.0/RC-Track-Studio-0.3.0-AI.zip.002) beside Setup. Keep both filenames unchanged. Version 0.4.19 reuses the 0.3.0 GPU pack. Setup joins and verifies the archive before extraction.
* **Portable use.** Run `RC-Track-Studio-0.6.0-Windows-x64-Setup.exe /extract "C:\Studio"` with an empty destination. To include GPU support, place the parts beside Setup first. Create an empty `portable.flag` beside `RCTrackStudio.exe` before opening it to keep the library there.

Installed sessions live in `%LOCALAPPDATA%\RC Track Studio\Library`. Quit Studio before copying the library.

## Install on macOS

Use a Mac with Apple silicon and macOS 14 or later. Download the [disk image](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.6.2-macos/RC-Track-Studio-0.6.2-macOS-arm64.dmg), check the [release files](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.6.2-macos) and drag RC Track Studio into Applications. The package uses an ad hoc signature and has no Apple notarization. See the Mac release for first launch instructions.

Use **File → Show Library in Finder** to find recordings in `~/Library/Application Support/RC Track Studio/Library`. Quit the app before making a backup. Logs are in `~/Library/Logs/RC Track Studio`.

Linux is on the roadmap.

## Troubleshooting

| What you see | What to try |
| --- | --- |
| No map appears | Mark a rectangle of four tile corners clockwise from the top left. Enter the tile counts and choose **Map my track**. For other floors use **Enter a size**. |
| A car is missing | Pause on a frame where the cars separate. Draw a tight box around the missing car. Changing the start clears the selection. |
| No lap appears | Check for two crossings in the same direction inside the interval. Make sure the line spans the lane without reaching the next one. |
| A lap shows **≈** or **Est.** | The car disappeared at a crossing. Move the line to a clear straight and save again. Studio reuses the saved paths. |
| The map has no sector times | Check the floor scale and look for a complete lap with clear crossings and good tracking coverage. |
| A trimmed iPhone clip stops early | Import it again in the current version. Studio checks for hidden frames and converts the imported copy when needed. |
| A name follows the wrong car | Review the first close pass. Pick a clearer starting frame and run again. Save the current session first. |

## Development and license

[Live preview and focused tests](docs/Development.md#daily-development) · [Run or build Studio](docs/Development.md) · [Release process](RELEASING.md) · [Report an issue](https://github.com/xiw019/RC-track-metric-analyzer/issues)

Studio uses the [Apache License 2.0](LICENSE). Bundled components retain their own licenses. Pull requests are welcome.
