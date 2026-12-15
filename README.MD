# RC Track Studio

Which corner cost you the lap? Import a race video, follow your car and compare two laps at the same point on the track. Studio estimates lap times, speed and acceleration from the footage. You can run it locally without a transponder or a cloud account.

[Windows x64 installer · 0.4.3](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.3/RC-Track-Studio-0.4.3-Windows-x64-Setup.exe) · [Mac with Apple silicon · 0.4.2](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.2-macos/RC-Track-Studio-0.4.2-macOS-arm64.dmg) · [Release history](https://github.com/xiw019/RC-track-metric-analyzer/releases)

[First practice session](docs/Practice.md) · [Troubleshooting](#troubleshooting) · [Measurement guide](docs/Reference.md) · [Developer setup](docs/Development.md)

![A phone on a tripod frames the circuit and the finish straight](frontend/src/guide/images/phone.webp)

## Time your first lap

Choose a clip with a fixed camera and a clear view of one straight. Two passes in the same direction give you one lap. Record three passes to compare two laps.

1. **Import.** Drop a video onto Studio or click **Choose a race video**. MP4, MOV, AVI, MKV and WebM files up to 512 MB are supported. If your file is larger, export a shorter clip before import.
2. **Track.** Let Studio find the tile seams. Check one square near the camera and another at the far end. Each should cover one 50 cm tile. Choose **Looks right, choose cars** if they match. Otherwise choose **Adjust the grid**.
3. **Cars.** Start with a short interval. Press **I** at a clear first frame and **O** after the last pass. Choose **Follow this car** for two cars with different paint, name them and select **Follow 2 cars**.
4. **Finish.** With a map, choose **Place the line** while tracking runs. If you skipped the scale or tracking has finished, open **Track** in Replay and choose **Move the finish line**. Drag across one lane and choose **Save finish line**.
5. **Replay.** Choose a bar under **Laps**. Pick another lap under **Compared with**, then open **Compare**. A positive gap means the selected lap is slower at that point.

**Try it without a video.** In Windows 0.4.3, select **See how to time your first lap** on the welcome screen or open **Guide** from a recording. Drag the blue ring onto the marked tile corner. In **Replay**, choose **Straight** or **Hairpin** and drag across the speed chart to follow the white dot on the map. These exercises work offline and leave your recording untouched. Mac 0.4.2 includes the earlier guide.

## Read a comparison

In the [Hong Kong exercise](docs/Practice.md#hong-kong-race-example), Green completed lap 1 in **10.278 s**. Red completed lap 2 in **10.120 s**. With Green selected, the finishing gap is **+0.158 s**. Watch how the gap changes through a turn to see whether Green lost time entering the corner or accelerating out of it.

On Windows 0.4.3, select a sector to pause at its start. Drag across **Compare** to see both speeds at the same distance. **Show frame** returns to the matching video frame. In **Consistency**, select a sector of the ideal lap to open the recording it came from. The Mac 0.4.2 build includes the analysis tabs and predates these shortcuts.

## Install on Windows

Use Windows 10 or 11 on an x64 PC with .NET Framework 4.8 and Microsoft Edge WebView2. Close Studio before upgrading. The [installer](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.3/RC-Track-Studio-0.4.3-Windows-x64-Setup.exe) is unsigned. Compare its SHA256 digest with the [published checksum](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.3/SHA256SUMS.txt).

* **CPU.** The installer includes the detector, Python, ONNX Runtime, OpenCV and FFmpeg. No separate developer tools are needed.
* **NVIDIA.** Select **Download NVIDIA GPU pack from GitHub** in Setup. Allow 10 GB of free space for the 3.03 GB download and extraction. If the download fails, you can continue on CPU.
* **Offline GPU setup.** Save [part 1](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.3.0/RC-Track-Studio-0.3.0-AI.zip.001) and [part 2](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.3.0/RC-Track-Studio-0.3.0-AI.zip.002) beside Setup. Keep both filenames unchanged. Version 0.4.3 reuses the 0.3.0 GPU pack. Setup joins and verifies the archive before extraction.
* **Portable use.** Run `RC-Track-Studio-0.4.3-Windows-x64-Setup.exe /extract "C:\Studio"` with an empty destination. To include GPU support, place the parts beside Setup first. Create an empty `portable.flag` beside `RCTrackStudio.exe` before opening it to keep the library there.

Installed sessions live in `%LOCALAPPDATA%\RC Track Studio\Library`. Quit Studio before copying the library.

## Install on macOS

Use a Mac with Apple silicon and macOS 14 or later. Download the [disk image](https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v0.4.2-macos/RC-Track-Studio-0.4.2-macOS-arm64.dmg), check the [release files](https://github.com/xiw019/RC-track-metric-analyzer/releases/tag/v0.4.2-macos) and drag RC Track Studio into Applications. The package uses an ad hoc signature and has no Apple notarization. See the Mac release for first launch instructions.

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

## Keep your results

Use the recording menu to group clips by track or date. **Draft** means a setup will disappear when you close or reload Studio. A completed analysis stays in the library. Export the results you want to keep before following a different interval of the same video.

Select **Laps CSV** for all cars or **Export** for frame data. The [measurement guide](docs/Reference.md) explains missing readings, speed units and the G meter.

## Development and license

[Run or build Studio](docs/Development.md) · [Release process](RELEASING.md) · [Report an issue](https://github.com/xiw019/RC-track-metric-analyzer/issues)

Studio uses the [Apache License 2.0](LICENSE). Bundled components retain their own licenses. Car detection and gap review use [Roboflow RF-DETR](https://github.com/roboflow/rf-detr). Pull requests are welcome.
