# RC Track Studio

Turn trackside video into a synchronized race replay. Pick a car, measure the track using Mini-Z tile seams and jump straight to the fastest lap. Compare the camera view with the overhead racing line, then scrub the speed and G-force charts to see where the car gained or lost time.

**Version 0.4.2 supports Windows 10 and 11 on x64 PCs and macOS 14 or later on Macs with Apple silicon.** The packaged app needs no onboard sensor, separate Python installation or cloud account.

[Download for Windows x64](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.2/RC-Track-Studio-0.4.2-Windows-x64-Setup.exe) · [Download for Mac with Apple silicon](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.2-macos/RC-Track-Studio-0.4.2-macOS-arm64.dmg)

Support for **Linux** is on the roadmap.

![Lap 3 replay with synchronized camera and overhead views, lap times, a G meter and the speed chart](docs/studio-replay.png)

*On lap 3, the car takes the hairpin at 11.1 km/h with an estimated 1.92 g of lateral acceleration. The 99.6% coverage means Studio recorded a position in 524 of 526 frames. Check the video to confirm it followed the right car.*

## What's new in 0.4.2

**Windows replay controls.** Select a sector to jump to its first frame. Drag on either chart in **Compare** to see the speeds of both cars at the same point. If every lap includes an estimated crossing, Studio offers to move the finish line so you can time the laps again using existing paths.

**Fewer lost cars.** When Studio loses a car for more than a few frames, for example while it slows through a hairpin or blurs along a straight, it now keeps looking for it through the whole gap. It searches only where the car could have driven, and accepts a car that is moving, not already taken by another car, and similar in colour to the car it lost. On a 13-second iPhone clip of one Mini-Z, the car was seen in 73% of frames instead of 49%. It is part of **Find cars again after a gap** in Settings, which is on by default.

### New in 0.4.1

**Trimmed iPhone clips.** A clip trimmed on an iPhone keeps hidden frames from before the cut. Studio now finds them on import and converts the clip once to a constant frame rate at full size. Before, such clips could stop with "Cannot decode frame", play back one frame at a time and time laps about 3.5% too long. Import an affected clip again to fix it.

### New in 0.4.0

**Three steps: Track, Cars, Replay.** Add a video and Studio starts looking for the 50 cm tiles straight away. When it finds them, it maps the track and shows it from above beside your video, with the matched grid drawn on the camera image. Choose **Looks right, choose cars** to go on, **Scan again** to look once more or **Adjust the grid** to fine-tune it. If it cannot find the tiles, it asks you to mark four tile corners, or to skip and time laps without speed.

**Choose cars from cards.** On the Cars step, Studio looks for the cars by itself. Choose **Follow this car** on each card you want and type a name on it. Draw a box around any car it missed. Pick the whole video or a part, then choose **Follow**.

**Set the finish line while you wait.** While Studio follows the cars, choose **Place the line** and drag across one lane on the overhead map. Lap times are ready when tracking finishes.

**A timing desk in Replay.** Pick a sector in the top row to pause at its start. Drag across the Compare chart or use the arrow keys to check both speeds and the time gap at the same place on the track. In Consistency, select any sector of the ideal lap to open its original lap at that sector. On the map, blue marks where the lap gains time and amber where it loses it. White diamonds mark braking points.

**Analysis tabs below the video**

- **Laps** ranks every car by best lap, gap, average of clean laps, best five average, best three laps in a row, consistency, top speed and maximum G. A top speed or maximum G must hold for 0.1 s, so a single bad frame cannot set a record. Pick a bar to replay a lap.
- **Compare** plots speed and the time gap along the lap, corner by corner.
- **Braking** shows where each car starts slowing for each corner and how repeatable that point is.
- **Consistency** shows every lap time per car and the ideal lap built from the car's best sectors.

Laps more than 7% slower than the car's median lap count as mistakes and stay out of the average and the consistency score. **More data** keeps the car cameras, telemetry, tracking coverage and frame data.

**Settings.** One page groups the track settings for this video, car tracking options and experimental features. Interlocking foam mats and technical details such as grid error and frame numbers are off by default.

### New in 0.3.7

**Quick guide.** Open the book icon in the toolbar or choose **See how to time your first lap** on the welcome screen. Browse five illustrated steps offline, from a fixed camera recording to a timed lap. Choose **Import and follow along** for a new video or **Guide me on my video** for an open recording. The strip above the video suggests the next step.

**New look.** Studio and the in-app guides use a graphite and blue theme.

### New in 0.3.6

**Learn car appearance.** Select at least two cars and a range longer than five seconds. Open **Tracking settings** to turn this option on or off. On a fixed camera view with clear traffic, Studio uses the CPU to learn from short paths in the recording. It checks that the model can distinguish cars visible at the same time. If that check fails or there are too few examples, standard tracking continues. The model stays in memory for this run. Detector weights remain unchanged.

In **Replay**, check **Appearance model** under **Tracking coverage**. An active model can help resolve close passes even when it records no returns. The return count covers only cars recovered through that model, across the whole selection. Use **Review** to check individual ReID matches for the selected car.

**Automatic track calibration.** When you open a recording without a scale, Studio looks for a grid of 50 cm tiles while you select cars. It tries straight seams first, then dotted joints on interlocking mats if the first pass finds no reliable fit. Choose **Review grid** to inspect the result. Nothing changes until you save. Studio skips the search when a recording already has a calibration, a preset grid or manual scale marks.

**Adjust the grid.** Drag any detected mark onto the correct seam crossing. Release it to update the fit. If the grid is unclear, choose **Mark corners** and follow the four prompts. Enter the tile counts, then select **Find seams from corners** to look for more intersections or save just the four corners.

**Set the finish line from above.** After saving the scale, choose **Set finish line** in Track. If you already have a replay, choose **Finish line** on the overhead map. Drag across one lane or click its two edges. Adjust the endpoints and choose **Save finish line** to update lap times for every car using the existing trajectories. Choose **Camera view** to work on the original image.

### Setup and preview in 0.3.5

**Find the tile grid.** On tracks with 50 cm tiles, Studio can start calibration without manual corners. Inspect the proposed grid over the camera image. Adjust individual points or discard the draft before saving.

**Preview a run.** Play just the selected interval, then click car thumbnails to build your lineup. Each new detection adds a car. Set the finish line and scale from the same panel.

**Resume a setup.** Switch recordings without losing the interval, car names, boxes or manual marks. The recording menu labels unfinished setups as **Draft** for the current session.

### Recording tools in 0.3.4

**Organize race footage.** Group recordings by event, track or practice day. Search by name and switch between folders without moving videos or changing saved results.

**Switch cars faster.** Replay reuses each car's trajectory and charts. Single lap playback and CSV exports keep the original frame numbers and measurements.

**Return to a recording sooner.** While Studio prepares a new video, existing previews can open without waiting for the encoder.

### Tracking changes in 0.3.3

**Follow close passes.** When two cars touch in the image, Studio uses paint and position to estimate their separate centers. Similar colors and long occlusions can still cause mistakes. Step through close passes in Replay to check both cars.

**Review uncertain returns.** A small moving patch after an occlusion now needs support from the car's appearance before it can take over the track. A gap can remain when the evidence is weak.

**Spend less time waiting.** The traffic tracker decodes the next frame while processing the current one. Studio builds the background in strips to reduce memory use and opens saved results with fewer copies.

Existing results remain available. Export any records you want to keep before running tracking again to apply the new matching rules.

## Studio features

- **Find cars offline.** RF-DETR suggests cars in a paused frame. Confirm a box to start tracking, or draw your own.
- **Choose the right device.** Studio tests CUDA before recommending a compatible NVIDIA GPU. The Windows base package includes CPU inference.
- **Follow up to six cars.** Studio uses motion and appearance to match cars between frames. Draw track limits to exclude spectators and movement outside the course.
- **Review missed frames.** Studio checks gaps from both directions and can search them again with RF-DETR. The lap clock can estimate a missed finish-line crossing while leaving uncertain telemetry blank.

[Install on Windows](#install-on-windows) · [Install on macOS](#install-on-macos) · [Analyze a race](#analyze-a-race) · [Inspect calibration](#using-mini-z-seams-as-a-calibration-grid) · [Run from source](#run-studio-from-source)

## Install on Windows

[Download the Windows x64 installer](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.2/RC-Track-Studio-0.4.2-Windows-x64-Setup.exe) · [All release files and checksums](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.2)

Use Windows 10 or 11 with .NET Framework 4.8 and the Microsoft Edge WebView2 Evergreen Runtime. The installer is unsigned. Compare its SHA256 hash with the [published checksums](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.2/SHA256SUMS.txt) before running it.

| Choose | Setup |
| --- | --- |
| **CPU** | Run `RC-Track-Studio-0.4.2-Windows-x64-Setup.exe`. The base app includes RF-DETR Small with a Mini-Z classifier, ONNX Runtime, Python, OpenCV and FFmpeg. |
| **NVIDIA GPU** | Setup recommends the optional pack when it detects the NVIDIA driver. Select **Download NVIDIA GPU pack from GitHub** and allow 10 GB of free space. Setup downloads 3.03 GB and verifies the combined SHA256 hash before unpacking. If the download fails, choose **Install** to continue on CPU or select the pack again to retry. |
| **Offline GPU install** | Version 0.4.2 reuses the GPU pack from version 0.3.0. Place [part 1](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.3.0/RC-Track-Studio-0.3.0-AI.zip.001) and [part 2](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.3.0/RC-Track-Studio-0.3.0-AI.zip.002) beside the installer. Keep both filenames unchanged. Setup joins them automatically and also accepts the original single archive. |
| **Portable** | Run `RC-Track-Studio-0.4.2-Windows-x64-Setup.exe /extract "C:\path\to\new-folder"` from a command prompt. Choose an empty folder. To include GPU support, place both parts beside the installer first. Open `RCTrackStudio.exe` in the extracted folder. |

### Choose the inference device

Open **Settings** and find **Processing**. Leave **Automatic** selected to test the graphics adapter and use CUDA when available. Studio runs a small calculation in a separate process and caches the result for the session. Choose **Graphics chip** or **Processor only** to override this setting. The GPU option requires the NVIDIA pack and a successful CUDA test.

Acceleration applies to **Find cars** and RF-DETR gap review. If a GPU gap scan fails, Studio retries on the CPU. Decoding, OpenCV tracking and telemetry run on the CPU. On one RTX 5090 system the initial device check took about 10 seconds and the first model load took about 20 seconds. Startup times vary.

Installed sessions live under `%LOCALAPPDATA%\RC Track Studio\Library`. For a self-contained library, create an empty `portable.flag` beside the extracted executable before launch. That copy uses the adjacent `Library` directory. Close the app before copying sessions between the two locations.

## Install on macOS

Use a Mac with Apple silicon and macOS 14 or later. Download [RC-Track-Studio-0.4.2-macOS-arm64.dmg](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.2-macos/RC-Track-Studio-0.4.2-macOS-arm64.dmg) from the [Mac release](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.2-macos), open it and drag **RC Track Studio** to Applications. You can also build the app yourself (see [Building the Mac app](#building-the-mac-app)).

The Mac app is a native window around the same local engine and interface as the Windows app. All processing stays on your Mac. OpenCV tracking, calibration and telemetry work the same as on Windows.

On Apple silicon, **Auto** can run RF-DETR on the Mac's GPU through Core ML. The first time the app checks the device, it compiles the model, compares the GPU result with the CPU result on fixed test images and times both. It recommends the GPU only when the detections match and the GPU is clearly faster. On an M4 Pro a 192 px search crop took about 24 ms on the GPU and 72 ms on the CPU. The check takes about 30 seconds on first launch and a few seconds afterwards. The compiled model, about 500 MB, is kept in `~/Library/Caches/RC Track Studio`. You can delete it. Studio never uses Core ML's CPU or Neural Engine modes for this model, because in testing they returned different detections. If the GPU fails during a scan, Studio retries on the CPU.

Sessions live in `~/Library/Application Support/RC Track Studio/Library`, and the log is in `~/Library/Logs/RC Track Studio`. Choose **File → Show Library in Finder** to open the library. Quit the app before copying sessions. Exports open the standard macOS save dialog. If you quit while tracking is running, Studio asks before it cancels the job.

The app is signed ad hoc and not notarized by Apple. The first time you open a downloaded copy, macOS blocks it. Choose **System Settings → Privacy & Security → Open Anyway**, then confirm. A copy you build on your own Mac opens normally. To share builds without this step, build with `--identity "Developer ID Application: …"` and notarize the result.

## Analyze a race

**Quick guide.** Open the book icon in the toolbar or choose **See how to time your first lap** on the welcome screen. All five illustrated steps are on one page and work offline. Choose **Import and follow along** for a new video or **Guide me on my video** for an open recording. The strip above the video suggests the next step. Click its step number for the illustration, or close the strip to continue on your own.

1. **Add a video.** Choose **Choose a race video** or drop an MP4, MOV, AVI, MKV or WebM file up to 512 MB. A fixed camera with a clear view of the whole track works best.
2. **Track.** Studio finds the 50 cm tiles and maps the track. Check that the grid sits on the tiles, then choose **Looks right, choose cars**. If Studio asks for help, mark four tile corners and enter the tile counts, or choose **Enter a size** on other surfaces. With a fixed camera, you can time laps even without a scale.
3. **Cars.** Choose **Follow this car** on each car Studio found, up to six, and type a name on each card. Draw a box around a missed car. Under **How much of the video?** keep the whole video or choose a part, then choose **Follow**.
4. **Finish line.** While the cars are being followed, choose **Place the line** and drag across one lane on the overhead map. You can also do this later in Replay under **Track → Move the finish line**. Laps update for every car without tracking again.
5. **Replay.** Pick a lap in the top row or under **Laps** to play it. The camera, overhead view and charts share one playhead. Use **Compare**, **Braking** and **Consistency** to find where the time goes.
6. **Customize and export.** In **Overlays**, toggle the car trail, tracking boxes, frame number, mini map, speed, acceleration, G meter, lap clock and fastest lap. Save the overhead map as PNG or choose **Export** for frame data as CSV or JSON.

To ignore people and obstacles beside the track, open **Settings** and choose **Draw** beside **Track limits**, then follow the cars again.

![Find cars with a suggested Mini-Z, Auto using an RTX 5090 and bidirectional tracking enabled](docs/studio-tracking.png)

*The 99% score applies to this detection in the paused frame. Open **Settings** to choose the processor or change how Studio handles gaps.*

### Organize recordings

Open the recording menu beside the Studio logo. Choose the folder icon next to a recording, type a name or pick an existing folder, then choose **Save folder**. Search by recording or folder name. Select **Ungrouped** to remove a recording from its folder.

Studio saves folder assignments in each user's library. Videos, calibration points, finish lines and tracking results stay in place. A folder disappears when its last recording leaves it.

**Draft** marks a recording with unfinished work. Switch between videos to resume the selected interval, named cars and manual calibration marks. Drafts last for the current session and disappear when you close the app, reload the page or sign out. A saved analysis stays available after restart.

### Analyze a short interval

In **Track**, move the playhead to the first frame you want. Choose **10 s**, **30 s** or **1 min** to try a short run. For precise control, press **I** at the start and **O** at the end, or type a time such as `01:15.500`, seconds such as `75.5` or a frame number such as `F120`. The highlighted interval includes both endpoints. **Full video** clears the interval.

Choose **Preview range** to watch the interval before starting analysis. Playback stops on the last selected frame unless looping is on. You can still drag the playhead anywhere in the recording.

Pick your cars on the first frame. **Find cars at start** returns there for you. Replay and gap review stay within the analyzed interval, and exports keep the original timestamps and frame numbers. The recording and its calibration stay intact. Each video has one current result, so export any tracks you want to keep before starting another run. To correct a single car while keeping earlier measurements, choose **Reselect car** in Replay and resume within the saved interval.

### Reproduce a crowded race start

Watch [M.A.R.A Auto’s recording of the 2023 Kyosho Mini Z Cup in Hong Kong](https://www.youtube.com/watch?v=twyn-rsIvxg&t=26s) from `00:26.18` to `00:53.06`. This is the first leg of the Wide Touring A Main. The [original channel](https://www.youtube.com/@maraauto) hosts the footage. This repository contains the instructions only.

1. Open a local copy you have permission to use in Studio 0.3.1 or later. For the full 1920 × 1080 recording at 60 fps, set **Analysis range** to `F1571` through `F3183`, inclusive. If your copy starts at a different time, begin about one second before the cars move.
2. In **Track**, draw a box around the white car with dark windows in the upper row of the starting grid. Its center is near (1487, 583), measured in pixels from the upper left. Leave track limits unset and turn off gap detection and **Bidirectional tracking** for the first run.
3. Start tracking and inspect **Replay**. Watch the white car cross the checkered grid, pass under the gantry and briefly leave the picture at the left edge around `00:28`. Check which car the box follows when it returns. Export the result before the next run if you want to compare both.
4. Repeat with the same white car. Use **Add car** for the pink and white car near (1540, 704), the green car near (1281, 769) and the red and white car near (1701, 624). Name each one by its paint. Around `00:34`, the pink and green cars run side by side near the far rail. Step through the pass and check that each name stays with its car.

Record identity changes separately from missing frames. A box can stay visible through a whole lap while following the wrong car.

For a shorter comparison, select just the green and red cars from step 4. Enable both gap detection and bidirectional tracking. In Replay, check the red car as it touches another car near the far rail, then watch the red tip of a moving pole pass over the lane around `00:34`. The marker should stay on the car. Use the camera cards to check both identities.

### Name cars and review identity

**Car cameras.** Open **Replay** after tracking two to six cars. Each card shows the car at the current frame. Match its number and color to the marker on the track. Select a card to switch Telemetry and Follow without moving the playhead. Switching cars during a lap returns to the full analyzed interval.

A **Gap** clears the image until tracking resumes. Calibrated recordings can also show speed. To hide the row and restore names on the track, turn off **Car cameras** in **Overlays**. Previously saved runs work without another analysis.

**Car records.** For a fixed camera, choose **Calibrate → Finish line** and mark both ends of a line across one lane. **Save finish line** times each car independently without requiring a distance scale. Use a clear section where the cars stay visible. For a moving camera, calibrate the track first.

Select any lap time or a personal best in **Car records** to play that interval. The camera shows the selected car’s trail in its own color. It fades over 1.2 seconds of video. Turn on **All car trails** in **Overlays** to compare cars. Breaks in a path mark missing observations or a manual reset. An estimated time means a crossing fell inside a gap.

**Laps CSV** lists the completed laps for all cars. **Path** saves the entire trajectory for one car. The download icon beside a time exports that lap with its closing frame. In the full trajectory, a shared crossing belongs to the next lap. Unconfirmed coordinates stay blank. Pixel positions use the original video frame. Speed and distance require a scale.

Select a car in **Track** and choose **Rename car**. You can use a driver name, a number or a nickname of up to 40 characters. In **Replay**, click the pencil beside the vehicle selector to rename a saved car without running the analysis again. Names appear on the video, in Telemetry and in both JSON and CSV exports. Each car keeps its original numeric ID and color.

When you select several cars, Studio learns to tell them apart from their colors and the layout of their markings. A kernel ridge classifier starts with your selections and learns from clear, isolated views as it tracks. Each car keeps up to eight examples in memory for that run. After a long gap, a distant match needs distinctive paint, a plausible size and consistent movement across consecutive frames.

In **Replay**, select a car in **Telemetry**. If it has any ReID matches, click **Review** beside the count to jump to each return. Check that the box stays on the same car. Identical liveries, motion blur and long obstructions can still cause missed matches or swapped identities.

## How tracking works

When a fixed camera shows at least three nearby cars with clear contrast against a dark track, Studio follows their movement and paint colors. If two visible cars touch, it checks the previous frame before separating them. A car returning from outside the picture must first appear at the edge and move back into view. Only selected cars get names and telemetry.

For other scenes with several selected cars, Studio pools foreground detections and local tracker proposals. It combines two Kalman motion models with appearance matching. Both methods use Hungarian assignment to give each detection to at most one car.

- **Find cars** runs RF-DETR on the paused frame. It checks up to 72 overlapping image crops, filters static objects using other frames and proposes up to six boxes. Click a suggestion or draw a box. A stationary or heavily occluded car may need manual selection.
- **Track limits** appears after calibration. Outline the drivable surface in the overhead view and add exclusion areas. Save and start tracking again. Camera registration maps detections onto that plane. Unaligned frames skip this test. Changing floor geometry or the lens profile resets the limits.
- **RF-DETR gap detection** searches up to ten frames after a camera observation. Only a visually detected, motion-consistent sequence between two observations can become an RF-confirmed measurement. When a car is missed for longer, Studio also searches every eighth frame of the gap where the car could have driven at its own top speed. It accepts a detection that is moving, not claimed by another car and similar in colour to the car at its last sighting. On a straight, where motion blur can hide a car from the detector, a moving blob can stand in, if it alone matches and the detector recognised the car before. The short search then fills the frames in between. **Bidirectional tracking** checks bounded gaps using optical flow in both directions. Positions with insufficient evidence stay missing. A manual correction after a gap can anchor the lap clock.
- **Manual correction** lets you reselect a single car when it returns. Resuming keeps earlier observations and starts a new speed window. Rerunning a multi-car session replaces previous results.
- **Scan gaps** uses the options under Track. Select **Rescan gaps** to repeat the review after changing them. JSON and CSV distinguish `rf-confirmed` and `bidirectional` positions from unconfirmed predictions. Keep the original video for visual verification. Measured coverage alone cannot establish identity accuracy.

## Timing, calibration and telemetry

### Placing a finish line on the overhead map

Save the calibration first. Choose **Set finish line** in Track or **Finish line** on the overhead map in Replay. Select a car to see its full path while placing the line. Choose a clear section that the car passes once per lap. Keep both endpoints on the visible track and avoid crossing an adjacent lane. The displayed length uses the saved track scale.

Zoom in and drag A or B to adjust the line. **Undo** reverses the last edit. To remove a saved line, choose **Clear line** and then **Remove finish line**. Saving updates each car's laps and fastest time without running vehicle detection again. The saved track limits stay in place.

Choose **Camera view** to place the line on the original video. Without a saved scale, **Set finish line** opens the camera view directly. A fixed camera can time laps this way.

### Timing through tracking gaps

Two consecutive passes across the finish line in the same direction define a lap. If the car disappears, Studio uses the last and next reliable positions of the same car. When the straight segment between them intersects the finish line, Studio assumes constant speed to estimate the crossing time. Both laps sharing that crossing show **Est.** and count in the fastest-lap ranking. A gap elsewhere keeps the original crossing times. Studio infers at most one crossing per gap and never extrapolates outside the observations. Millisecond display precision can exceed video accuracy.

Telemetry remains blank when observations are missing. Use the channel selector for speed, acceleration, longitudinal G, lateral G, combined G and turn rate.

### Using Mini-Z seams as a calibration grid

Each tile measures 0.50 × 0.50 m. Some recordings have a premarked full-track grid. Turn off **Track grid** to go back to the original four corners or to create a custom fit. The finish line is independent of the grid.

In **Replay**, click the points and RMS badge to see how the calibration lines up with the camera image. You can also choose **Calibrate → Inspect calibration**. Toggle the fitted grid, observed marks or offsets. Click a point to inspect its residual in the full fit. The overall RMS comes from separate fits that each leave one point out.

![Calibration inspection with 16 measured tile intersections overlaid on the camera view and a 2.50 cm validation RMS](docs/studio-calibration.png)

*The cyan grid follows the floor plane. Green dots mark the 16 measured intersections. In this example, the grid predicted held-out points with a root mean square error of 2.50 cm. Radial correction did not improve the fit consistently enough for Studio to apply it.*

When you open a recording without a scale, Studio searches for tile seams starting at the first frame of your selected interval. It aligns sample frames to reduce the effects of moving cars and compression noise. Open **Calibrate** to see the grid on the video, then choose **Review grid** to inspect up to 96 measured points, the dimensions and the validation error.

**Check the scale first.** One grid square should cover exactly one 50 cm tile. A faint seam can make two tiles look like one, even when the reported error is small. Zoom in on several rows, especially at the far end of the track. Choose **Discard** to keep the previous setup or **Save calibration** to apply the new fit. Changing the floor geometry clears existing track limits.

**Adjust a grid mark.** Drag a detected point onto the seam crossing in **Calibrate** or **Review grid**. Release it to update the grid and the validation error. Its column and row stay fixed. Press Esc during a drag to cancel it, or choose **Undo move** afterward. To adjust a saved custom grid, open **Inspect calibration** and save when satisfied. The original preset grid stays unchanged.

If the seams are unclear or two grids fit equally well, Studio prompts you to mark the corners. You can also move to a clearer frame and retry the search there. To stop a running search, choose **Use corners** in Track or **Mark corners instead** in Calibrate. A fixed camera usually gives the clearest result.

Mark a rectangle clockwise from the top left on a single frame. Span at least 3 × 3 tiles if possible. Enter the number of columns and rows, then choose **Find seams from corners**. Studio searches both grid directions and rejects intersections that disagree with the floor plane. Check the extra marks before applying the fit. You can close the editor and save the four corners alone.

In **Edit points**, drag marks to the actual seams, including the four blue corners. Click an empty spot to add an intersection. Check the column and row numbers. The upper left corner starts at (0, 0). Points to its left or above it can have negative indices. Use 12 to 96 points in total, covering at least three tiles on both axes. **Preview fit** lets you check the result. Choose **Keep changes** to return your adjustments to the editor. **Fit & apply** saves the custom scale and recalculates the replay. The original preset remains available through **Track grid**.

The fit rejects inconsistent points and compares a plane projection with a projection that also corrects radial distortion. A radial term is used only when it consistently improves predictions for held-out intersections. A wide action camera can need a radial coefficient near −0.08. Seams near the frame edge are counted after this correction, so distortion does not cause good points to be rejected. The reported RMS in centimeters measures the agreement of accepted ground points under leave-one-out validation. It does not measure vehicle position or speed accuracy. Raised rails, posts and car roofs can still appear displaced. The projection cannot recover floor sections outside the frame.

### Optional camera calibration

For a separate lens calibration, download the 10 × 7 square checkerboard in **Calibrate**. Print it on A4 landscape and mount it flat. Use the same camera lens, zoom, stabilization, resolution, frame rate and processing as your race footage. Keep the camera fixed. Record 10–25 seconds while moving the whole board from the center to the edges and varying its distance and tilt. The solver needs at least ten usable views. A saved board calibration takes priority over the radial estimate from the floor. Its reprojection error is in pixels.

### Choosing the overhead colors and speed unit

Choose **Speed** or **Trend** below the overhead map or in **Overlays**. Both modes use gray for missing readings.

* **Speed** shows absolute speed. The line changes from red through yellow and blue to green as speed increases. The scale starts at zero and covers the fastest speed recorded across all cars. It stays fixed when you switch cars, select a lap or choose **Last 5 s**.
* **Trend** shows where the car accelerates in green, holds a steady speed in cyan or slows in red. The legend shows the acceleration threshold in m/s².

Choose **km/h** or **mph** in **Overlays** to update the camera, car cards, map, telemetry and speed chart together. In **Speed** mode you can also switch units beside the color scale. Recorded speeds stay in km/h in both CSV and JSON exports.

Hover over the path to see a frame and its reading. Click to jump to that moment. Choose **PNG** to save the current map and legend.

### Reading acceleration

The app aligns frames to a reference before projecting to the floor. If no features can be matched, it assumes a fixed camera and flags this in the footer. Gaps in tracking, alignment failures and manual corrections interrupt the measurement. The speed display uses up to five frames. Acceleration estimates the slope of scalar speed over roughly 0.18 seconds on either side of the frame, with at least five frames per side. It does not measure steering forces, throttle or brake input.

In the acceleration readout, green indicates acceleration above +1.5 m/s², red indicates deceleration below −1.5 m/s² and cyan indicates the range in between. Gray means too few continuous observations. The CSV fields `accel_m_s2` and `phase` use the same convention. The original footage and raw image coordinates are preserved.

### G meter

Replay shows the selected car's estimated acceleration on the track plane. Choose **G meter** in **Overlays** to show or hide the camera overlay. The dot moves up while speeding up, down while slowing, and toward the direction of the turn. The trace covers the last 0.45 seconds. The outer ring scales to the car's highest measured value and stays fixed while seeking.

The meter uses the same uninterrupted observation window as the acceleration colors. The software fits the slope of the unwrapped direction of travel and estimates speed over that window. The CSV and JSON exports include these fields.

| Field | Meaning |
| --- | --- |
| `g_long` | Rate of change of speed divided by 9.80665 m/s² |
| `g_lat` | Speed times signed turn rate in radians per second divided by 9.80665 m/s² |
| `g_total` | Magnitude of the two horizontal components, excluding gravity |
| `turn_rate_dps` | Turn rate in degrees per second, positive for right turns |

The meter needs a calibrated track. It leaves gaps near stops (below 0.35 m/s), unreliable changes in direction, missed frames and manual resets. The estimates reflect the path of the tracked point. They can differ from body-mounted sensor readings, particularly during a slide. Calibration error and tracking jitter affect the values, and short peaks can be smoothed out.

## Run Studio from source

Use a Python 3.11 environment, Node.js with npm and FFmpeg on your PATH. Build the React interface and start the local FastAPI server from the repository root.

```powershell
python -m pip install -r requirements.txt
cd frontend
npm ci
npm run build
cd ..
python desktop.py --open
```

| Local mode | Address | Session storage |
| --- | --- | --- |
| `python desktop.py --open` | [Single-user Studio](http://127.0.0.1:8787/) | `local_data/users/local/` |
| `python studio.py` | [Account-based Studio](http://127.0.0.1:8000/) | `data/users/<username>/` |

Both servers listen on localhost. Account mode uses `data/users.json` and each account's video library. Create an account with `python -c "from src.auth.users import UserManager; print(UserManager('data/users.json').register('name', 'password'))"`. After a successful rerun Studio keeps the prior result as `previous.json`.

Git excludes recordings, model checkpoints, installed runtimes and binaries. To enable CPU detection from source, install `onnxruntime` and supply `models/rf-detr-small/mini-z.onnx`. The build steps below cover exporting this model. CUDA requires compatible PyTorch, Torchvision, Transformers and Safetensors packages and the RF-DETR Small checkpoint. OpenCV tracking works without the model.

With single-user Studio running, use `python export_session.py` or `python export_session.py recording.mov`. Each export creates a new folder under `local_data/exports/` containing the private recording, an offline replay and telemetry files.

### Frontend development

Run `python studio.py`, then `npm run dev` inside `frontend`. Vite proxies `/api` to the local backend. For normal use, build the frontend and let FastAPI serve it from the same origin. Run `python -m unittest discover -s tests -v` for backend checks and `npm run build` for TypeScript and production compilation.

### Project layout and releases

Features live in one place: the engine in `src/` and the interface in `frontend/`. `apps/` only packages them. `apps/entry.py` starts the engine inside both desktop apps, `apps/common.py` stages the same files for each build, and `apps/windows` and `apps/macos` hold the native window, installer and build script for each platform. The user guide in each app is assembled from the shared steps in `apps/guide/steps.txt` and a short platform part. Both platforms share the version in `VERSION`. See [RELEASING.md](RELEASING.md) for branches, tags and how each platform is released.

### Building the Windows app

On the configured Windows development machine install the frontend dependencies with `npm ci` in `frontend`. Use the project's x64 Conda Python 3.11 from the repository root. Supply the local RF-DETR Small checkpoint under `models/rf-detr-small`, the Transformers runtime under `runtime`, and the base Python ONNX Runtime package. These large inputs are outside Git.

```powershell
python -I -B apps/windows/package_runtime.py
python -I -B apps/export_onnx.py
# Optional NVIDIA pack. Build it first so setup can verify the matching ZIP.
python -I -B apps/windows/package_ai.py
python -I -B apps/windows/build_studio.py --skip-runtime
```

The final build stages ONNX automatically. The script reads the pinned Microsoft.Web.WebView2 1.0.4402.50 NuGet package from Downloads or `--sdk`, and uses the .NET Framework C# compiler. See `apps/windows/package_runtime.py` for native dependencies, FFmpeg and license file inputs. Find the installer and portable ZIP under `local_data/builds/v<version>`. For local validation, run the installer with `/extract "C:\path\to\new-folder"` to unpack without installing.

### Building the Mac app

Install the Xcode Command Line Tools (`xcode-select --install`), [uv](https://docs.astral.sh/uv/) and Node.js. From the repository root run

```bash
python3 apps/macos/build_studio.py
```

The script builds the React interface and downloads a standalone CPython 3.11 through uv. It installs the packages in `apps/macos/requirements.txt` into the bundle and adds a static FFmpeg build from the imageio-ffmpeg wheel. It then compiles the Swift window in `apps/macos/StudioApp.swift` for this Mac's architecture. The bundle runs `apps/entry.py`, the same engine entry point as the Windows app. It signs the bundle ad hoc and checks that the bundled interpreter can start the engine without your Python installation. The app and disk image are written to `local_data`.

To include **Find cars**, RF-DETR gap review and Apple GPU acceleration, download [Roboflow/rf-detr-small](https://huggingface.co/Roboflow/rf-detr-small) into `models/rf-detr-small`, export it with `python apps/export_onnx.py` in an environment with PyTorch, Transformers and ONNX Runtime, then rebuild. The script's random-input check can report a few swapped low-confidence boxes. Those are near-ties in the detector's query ranking, not a different model. Without the model the app still tracks a car you select by hand. Use `--app-only` to skip the disk image, `--skip-web` to reuse `frontend/dist`, and `--gpl` to point to the GPLv3 text shipped with FFmpeg. Homebrew's FFmpeg copy is used by default when it is installed.

## Contributing

Report bugs and request features through GitHub Issues. Pull requests are welcome.

## License

The project uses the [Apache License 2.0](LICENSE). Bundled third-party components retain their own licenses.

## Acknowledgments

- [Roboflow RF-DETR](https://github.com/roboflow/rf-detr) for car detection and gap review
- Inspired by professional motorsport telemetry systems
