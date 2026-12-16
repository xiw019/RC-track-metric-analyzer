# RC Track Studio

Analyze an RC race from a fixed camera recording. Follow up to six cars, compare laps at the same spot on the track and see where drivers gain or lose time. The software runs locally without a transponder or cloud account.

[Windows x64 installer · 0.4.7](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.7/RC-Track-Studio-0.4.7-Windows-x64-Setup.exe) · [Mac with Apple silicon · 0.4.5](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.5-macos/RC-Track-Studio-0.4.5-macOS-arm64.dmg) · [Release history](https://github.com/xiw019/RC-track-metric-analyzer/releases)

[First lap](#time-your-first-lap) · [Race analysis](#where-did-green-lose-the-lap) · [Replay walkthrough](docs/Replay.md) · [Telemetry](#read-the-car-in-motion) · [Tracking](#follow-cars-through-traffic) · [Exports](#keep-your-results) · [Troubleshooting](#troubleshooting) · [Build from source](docs/Development.md)

![The five steps in Studio. A driver aligns a tile corner, checks two cars and the finish line, then follows a dot along the speed chart.](docs/showcase/Guide.gif)

**Try the guide without a video.** In Windows 0.4.7, select **See how to time your first lap** on the welcome screen or open **Guide** from a recording. The tile and speed exercises work offline. Prefer still images? [Follow the illustrated guide at your own pace.](docs/Practice.md)

## New in Windows 0.4.7

Studio keeps recent tracking outcomes available when another run starts. A delayed cancellation cannot stop a newer job. If saving a new track is interrupted, Studio checks for unfinished work at startup and recovers the previous result when safe. Existing recordings, saved sessions and exports keep their formats.

## Review a session

Open **Report** to see lap times, sector splits, fastest lines and potential gains. Select a lap to replay it in **Track Metric**. Switch to **Lap Analysis** or **Telemetry** to compare the same point on two laps. To open the familiar editing and export controls, choose **All tools**. Every recording opens in the same workspace. When distance data is incomplete, you can review the video timeline and recorded lap times. Lap comparison requires two complete distance traces.

Choose **Save session**, enter a name and save before changing the finish line or running tracking again. Open **Sessions** and choose **Saved sessions** to review the earlier result. Each saved session keeps its own timing, trajectories, calibration and available overhead image. Playback uses the original recording. Keep the whole library together when making a backup.

The language button switches between English and Simplified Chinese. Your choice is remembered on this device.

## What can I measure?

| Your goal | What to try |
| --- | --- |
| Check a personal best | Record two clear passes in the same direction. Replay the timed lap and check the fastest time. |
| Follow a race | Name up to six cars on a clear frame. Watch individual camera cards, trails, times and tracking coverage. |
| Find a faster line | Calibrate the floor and compare two laps. Follow the gap on the map and inspect sector times and speeds. |
| Practice a corner | Compare several passes to see where slowing begins and how much the minimum speed varies between turns. |
| Check consistency | Record at least three clean laps for a score. Compare your best time with the ideal lap built from your best sectors. |

[Windows setup and NVIDIA support](#install-on-windows) · [Mac setup](#install-on-macos) · [How measurements work](docs/Reference.md)

## Time your first lap

### 1. Film three passes

Mount a phone sideways above the barriers. Frame the whole circuit, including the seams at the far end. Keep the camera still and record past the third crossing of the same straight. The first pass starts the clock. The next two give you a pair of laps to compare.

Click **Choose a race video** or drop a file onto Studio. MP4, MOV, AVI, MKV and WebM files up to 512 MB are supported. If the file is larger, export a shorter clip before import.

### 2. Check the automatic map

| Find the tile corners | Verify the same tile from above |
| --- | --- |
| ![Detected seam crossings with a blue point to adjust](docs/lessons/Scale.png) | ![The same tile becomes a square in the overhead grid](docs/showcase/Overhead.png) |

In **Track**, **RCP Tile Detection** finds corners, sets the floor scale and builds the overhead view. Check one tile close to the camera and one far away. Each square should cover one 50 cm tile. If both match, choose **Looks right, choose cars**. Otherwise drag a mark onto the right corner and choose **Save grid**. Use **Adjust the grid** for manual setup. Press Esc to cancel a drag.

If Studio cannot find the grid, mark a rectangle clockwise from the top left. Four tiles across and three down measure 2 m by 1.5 m. For a different surface, choose **Enter a size** and enter measured dimensions in meters. **Skip, laps only** lets you time a fixed camera clip without speed readings.

### 3. Pick a short interval and name the cars

For a five minute recording, start with 30 seconds. In **Cars**, pause when the cars are separate and select **30 s** under **Analysis range**. Extend the interval until it contains enough passes. Use **Preview range** before selecting cars.

| In the player | Action |
| --- | --- |
| **I** and **O** | Set the first and last frames of the interval, both included |
| **Space** | Play or pause |
| **←** and **→** | Move one frame at a time while the player has focus |
| **Full video** | Reset the range |

![White and Red have solid boxes. The purple car in the dashed box remains outside the selection.](docs/lessons/Cars.png)

Choose **Follow this car** for each car you want. Name the two selected cars **White** and **Red** in this example. Draw a tight box around a missed car. Check that the button says **Follow 2 cars**, then press it. Changing the start clears the selection.

### 4. Draw the finish line across one lane

![Endpoints A and B span one lane on the near straight](docs/lessons/Finish.png)

With a map, select **Place the line** while Studio follows the cars. Drag from A to B across one clear straight as shown above. Keep the endpoints out of the next lane. Choose **Save finish line**.

Already in **Track Metric**? Open **All tools → Track → Move the finish line**. Without a scale, use the camera view. Saving a new line recalculates all cars from the recorded paths, so you can try a different location without running detection again.

### 5. Review a lap in Track Metric

In Windows 0.4.7, **Track Metric** brings the cameras, both track views and lap timing into one workspace. Older versions call this step **Replay**.

Select a driver in **Car focus**. Drag the dividers to resize the camera and both track views. The telemetry strip shows current and average speed, top speed, acceleration, G force, distance and best lap time.

**Bird’s Eye View** follows the lap playing in the video. Before the first timed lap and after the last one, it shows just that partial lap. **Simulated Track** defaults to the selected driver’s fastest lap. Choose a row in **Laps** to replay that lap on both maps. Hover over either line for a reading or click it to pause at that frame.

* **Bird’s Eye View** shows absolute speed on the calibrated camera image. The line changes from red through yellow and blue to green as speed rises. Choose km/h or mph under **Overlays**.
* **Dashed lines** show estimated positions between two sightings of the same car. Studio draws a straight segment only when both sightings are within half a second and the displacement is plausible. A hollow marker follows the estimate. Longer gaps and manual corrections break the line. This display does not change lap times or fill in missing speed or acceleration data.
* **Simulated Track** shows acceleration in green, steady speed in cyan and deceleration in red. Hover for a signed reading in m/s². Gray means the reading is unavailable. Coasting or turning can also slow the car. When the grid and track limits are clear, Studio draws the circuit behind the line. Amber dashes mark inferred rails. Use the layers button to hide or show them.
* **Consistency** plots lap times for each driver. Amber rings indicate excluded laps. Select an ideal sector to inspect its source lap.

Select a lap in **Laps**, then choose another lap under **Compared with**. Compare your own laps or switch to a rival. In Windows 0.4.7, choose a sector to pause at its start. Drag across **Compare** and select **Show frame** to see the matching moment in the video.

The current Apple silicon release is 0.4.5. The new analysis pages, named sessions and language switch are available in Windows 0.4.7.

## Where did Green lose the lap?

Green reached the halfway point **0.378 s faster than Red**, yet finished **0.075 s slower**. Open **Compare** and follow the amber line toward turn 7 to see where the advantage disappeared.

![Studio compares Green lap 1 and Red lap 2 at 20.04 m. The speed curves above line up with the cumulative time gap below.](docs/showcase/Compare.png)

At **20.04 m**, Green was doing **14.9 km/h** and Red **13.8 km/h**. Green lost **0.453 s** relative to Red over the rest of the lap. Select **Show frame** near the steep rise between T6 and T7 to check for traffic.

![Green gains time in the first two sectors and loses 0.387 seconds in sector 3](docs/showcase/Sectors.png)

| Open | Try this |
| --- | --- |
| [Laps](docs/Replay.md#1-pick-two-laps) | Compare personal bests, averages, top speeds and maximum G. |
| [Compare](docs/Replay.md#2-find-the-swing) | Follow the gap from entry to exit and inspect the matching video frame. |
| [Braking](docs/Replay.md#3-check-the-braking-points) | Compare the spread of slowing points at turns 2 and 3. |
| [Consistency](docs/Replay.md#4-build-an-ideal-lap) | Open the source of each best sector and see how Green could reach 9.999 s. |

These charts use a calibrated run from [M.A.R.A Auto’s Hong Kong race recording](https://www.youtube.com/watch?v=twyn-rsIvxg&t=26s). The [timing exercise](docs/Practice.md#hong-kong-race-example) uses a different finish line and gives a gap of **0.158 s**. [See both setups and work through the charts.](docs/Replay.md)

## Read the car in motion

![Green at 18.6 km/h. The G meter shows lateral acceleration and the coverage panel has one identity match to review.](docs/showcase/Telemetry.png)

Open **More data** in a calibrated session. Here Green is turning right at **18.6 km/h**. Its speed is nearly steady, yet the G meter reads **1.28 g** because the car is changing direction. The estimates come from the path in the video.

| Camera and map controls | Practice speed chart |
| --- | --- |
| ![Overlay settings for speed units, trails, clocks and the G meter](docs/showcase/Controls.png) | ![A slow hairpin in red lines up with a trough in the example speed chart](docs/lessons/Replay.png) |

* **Camera.** Use **Overlays** to show the selected car’s fading trail or every car’s trail. Toggle boxes, car cameras, lap clock, fastest lap, mini map and G meter.
* **Analysis map.** Under **More data**, choose **Speed** for red, yellow, blue and green in order of increasing speed. Choose **Trend** for slowing in red, steady speed in cyan and acceleration in green. Gray marks a missing reading.
* **Lap comparison.** Open **More data** to see the comparison map. When two comparable laps are active, blue shows time gained and amber shows time lost. White diamonds indicate braking points. Check the legend before interpreting the colors.
* **Units.** Choose **km/h** or **mph** in **Overlays**. CSV and JSON keep speeds in km/h.

## Follow cars through traffic

Studio uses [RF-DETR](https://github.com/roboflow/rf-detr) for car detection and gap review. During tracking, motion and paint help keep each name on its car. For similar liveries, start with a clear view of both vehicles and use more than five seconds of footage.

![Car tracking settings for processing, gap recovery and learning the appearance of similar cars](docs/showcase/Tracking.png)

1. In **Settings**, enable **Find cars again after a gap** to search after an obstruction. **Double-check gaps** follows the missing section from both directions.
2. **Tell similar cars apart** learns from clear views in this clip. Similar paint, contact and long obstructions can still cause a swap.
3. Watch both **Car cameras** through the first close pass. Use the arrows under **Tracking coverage** to visit gaps and **Review** to inspect a return. High coverage alone cannot confirm identity.

[Review uncertain matches and estimated crossings](docs/Reference.md#tracking-gaps) · [Check the floor scale and exclude areas outside the track](docs/Reference.md#check-the-floor-scale)

## Keep your results

Group recordings by track or date using the folder icon in the recording menu. A **Draft** lasts until you close or reload Studio. Completed analyses stay in your local library. Save an export before following a different interval of the same video.

| What to save | Where to find it |
| --- | --- |
| Times for every car | **Car records → Laps CSV** |
| One car or one lap | **Path** or the download button beside a lap |
| All frames or the full analysis | **Export → Frame data** for CSV or **Full analysis** for JSON |
| Analysis map with its legend | **More data** → **PNG** on the map |

[Read a sample export](docs/Replay.md#read-a-sample-export) · [Field definitions and measurement limits](docs/Reference.md#speed-and-acceleration)

## Install on Windows

Use Windows 10 or 11 on an x64 PC with .NET Framework 4.8 and Microsoft Edge WebView2. Close Studio before upgrading. The [installer](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.7/RC-Track-Studio-0.4.7-Windows-x64-Setup.exe) is unsigned. Compare its SHA256 digest with the [published checksum](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.7/SHA256SUMS.txt).

* **CPU.** The installer includes the detector, Python, ONNX Runtime, OpenCV and FFmpeg. No separate developer tools are needed.
* **NVIDIA.** Select **Download NVIDIA GPU pack from GitHub** in Setup. Allow 10 GB of free space for the 3.03 GB download and extraction. If the download fails, you can continue on CPU.
* **Upgrades.** Setup updates existing shortcuts and removes older installations after the new files are in place. Your recordings and sessions stay in the library. If an older copy is still open, close it and launch the new version to finish cleanup. Portable copies and folders with extra files stay in place.
* **Offline GPU setup.** Save [part 1](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.3.0/RC-Track-Studio-0.3.0-AI.zip.001) and [part 2](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.3.0/RC-Track-Studio-0.3.0-AI.zip.002) beside Setup. Keep both filenames unchanged. Version 0.4.7 reuses the 0.3.0 GPU pack. Setup joins and verifies the archive before extraction.
* **Portable use.** Run `RC-Track-Studio-0.4.7-Windows-x64-Setup.exe /extract "C:\Studio"` with an empty destination. To include GPU support, place the parts beside Setup first. Create an empty `portable.flag` beside `RCTrackStudio.exe` before opening it to keep the library there.

Installed sessions live in `%LOCALAPPDATA%\RC Track Studio\Library`. Quit Studio before copying the library.

## Install on macOS

Use a Mac with Apple silicon and macOS 14 or later. Download the [disk image](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.5-macos/RC-Track-Studio-0.4.5-macOS-arm64.dmg), check the [release files](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.5-macos) and drag RC Track Studio into Applications. The package uses an ad hoc signature and has no Apple notarization. See the Mac release for first launch instructions.

Use **File → Show Library in Finder** to find recordings in `~/Library/Application Support/RC Track Studio/Library`. Quit the app before making a backup. Logs are in `~/Library/Logs/RC Track Studio`.

Linux is on the roadmap.

## Troubleshooting

| What you see | What to try |
| --- | --- |
| No map appears | Mark a rectangle of four tile corners clockwise from the top left. Enter the tile counts and choose **Map my track**. For other floors use **Enter a size**. |
| A car is missing | Pause on a frame where the cars separate. Draw a tight box around the missing car. Changing the start clears the selection. |
| No lap appears | Check for two crossings in the same direction inside the interval. Make sure the line spans the lane without reaching the next one. |
| A lap shows **Est.** | The car disappeared at a crossing. Move the line to a clear straight and save again. Studio reuses the saved paths. |
| The map has no sector times | Check the floor scale and look for a complete lap with clear crossings and good tracking coverage. |
| A trimmed iPhone clip stops early | Import it again in the current version. Studio checks for hidden frames and converts the imported copy when needed. |
| A name follows the wrong car | Review the first close pass. Pick a clearer starting frame and run again. Export the current result first. |

## Development and license

[Live preview and focused tests](docs/Development.md#daily-development) · [Run or build Studio](docs/Development.md) · [Release process](RELEASING.md) · [Report an issue](https://github.com/xiw019/RC-track-metric-analyzer/issues)

Studio uses the [Apache License 2.0](LICENSE). Bundled components retain their own licenses. Pull requests are welcome.
