# RC Track Studio

## Windows app

Open **RCTrackStudio.exe** in the extracted Windows x64 folder or run **RC-Track-Studio-0.2.0-Windows-x64-Setup.exe** for a per-user installation. Windows 10 or 11 needs .NET Framework 4.8 and the Microsoft Edge WebView2 Evergreen Runtime. The app includes the CPU tracker, Python, OpenCV and FFmpeg. The optional RF-DETR model is excluded.

Installed sessions live under `%LOCALAPPDATA%\RC Track Studio\Library`. For a self-contained library, create an empty `portable.flag` beside the extracted executable before launch. That copy uses the adjacent `Library` directory. Close the app before copying sessions between the two locations.

To build on the configured Windows development machine, install the frontend dependencies with `npm ci` in `frontend`. Run `python -I -B windows/build_studio.py` with the project's x64 Conda Python from the repository root. The script reads the pinned Microsoft.Web.WebView2 1.0.4402.50 NuGet package from Downloads or `--sdk`, and uses the .NET Framework C# compiler. See `windows/package_runtime.py` for native dependencies, FFmpeg and license file inputs. The installer and portable ZIP are written to `local_data`. For local validation, run the installer with `/extract "C:\path\to\new-folder"` to unpack without installing.

## Local web workspace

On the configured Windows machine, start `RCTrackStudio.exe` or `Start-RC-Studio.cmd`. Keep the local service running and open [RC Track Studio](http://127.0.0.1:8787/). The server listens on this computer only.

1. Drop a recording into the workspace or choose **Import video**. Supported formats include MP4, MOV, AVI, MKV and WebM up to 512 MB. Switch recordings at the top of the workspace.
2. In **Track**, pause on a clear frame and click the car or drag a box around it. If tracking breaks, use the frame data to reselect the car when it returns. Resuming a single track keeps its earlier observations and starts a new speed window. Rerunning a multi-car session replaces the previous results.
3. In **Calibrate**, mark four seam intersections on the ground in clockwise order from the top left. Choose a large rectangle. Enter the number of 50 cm tiles across and down. Use custom dimensions in meters for other tracks. Mark a finish line for lap timing.
4. In **Replay**, the camera, overhead view and telemetry share one playhead. Select a lap or **Fastest lap** to replay that interval and **Full session** to leave it. Click the colored path or chart to jump to a frame. Use **Overlays** to choose the camera instruments, track graphics and lap clocks. You can export an overhead PNG, CSV or JSON.

### Timing through tracking gaps

Two consecutive passes across the finish line in the same direction define a lap. If the car disappears, Studio uses the last and next reliable positions of the same car. When the straight segment between them intersects the finish line, Studio assumes constant speed to estimate the crossing time. Both laps sharing that crossing show **Est.** and count in the fastest-lap ranking. A gap elsewhere keeps the original crossing times. Studio infers at most one crossing per gap and never extrapolates outside the observations. Millisecond display precision can exceed video accuracy.

Telemetry remains blank when observations are missing. Use the channel selector for speed, acceleration, longitudinal G, lateral G, combined G and turn rate.

### Using Mini-Z seams as a calibration grid

Each tile measures 0.50 × 0.50 m. Some recordings have a premarked full-track grid. Turn off **Track grid** to go back to the original four corners or to create a custom fit. The finish line is independent of the grid.

In **Replay**, click the points and RMS badge to see how the calibration lines up with the camera image. You can also choose **Calibrate → Inspect calibration**. Toggle the fitted grid, observed marks or offsets. Click a point to inspect its residual in the full fit. The overall RMS comes from separate fits that each leave one point out.

For a new recording, choose four visible corners spanning at least 3 × 3 tiles if possible. Enter the tile counts, then choose **Refine with 50 cm tiles → Auto-detect seams**. A recording with a preset grid can start directly from **Calibrate → Auto-detect seams**. Studio chooses four measured corners from the preset and searches the image for additional seams. The detector samples local image contrast in both grid directions and rejects intersections that disagree with the floor plane.

Review the candidates in the reference frame. Use the actual seam, even when the guide misses it. Move, add or remove points and check their column and row numbers. The top-left corner starts at (0, 0). Points to its left or above it can have negative indices. Use 12 to 96 points in total, covering at least three tiles on both axes. **Preview fit** leaves the current calibration unchanged. **Fit & apply** saves the custom scale and recalculates the replay. The original preset remains available through **Track grid**.

The fit rejects inconsistent points and compares a plane projection with a projection that also corrects radial distortion. A radial term is used only when it consistently improves predictions for held-out intersections. The reported RMS in centimeters measures the agreement of accepted ground points under leave-one-out validation. It does not measure vehicle position or speed accuracy. Raised rails, posts and car roofs can still appear displaced. The projection cannot recover floor sections outside the frame.

### Optional camera calibration

For a separate lens calibration, download the 10 × 7 square checkerboard in **Calibrate**. Print it on A4 landscape and mount it flat. Use the same camera lens, zoom, stabilization, resolution, frame rate and processing as your race footage. Keep the camera fixed. Record 10–25 seconds while moving the whole board from the center to the edges and varying its distance and tilt. The solver needs at least ten usable views. A saved board calibration takes priority over the radial estimate from the floor. Its reprojection error is in pixels.

### Reading acceleration

The app aligns frames to a reference before projecting to the floor. If no features can be matched, it assumes a fixed camera and flags this in the footer. Gaps in tracking, alignment failures and manual corrections interrupt the measurement. The speed display uses up to five frames. Acceleration estimates the slope of scalar speed over roughly 0.18 seconds on either side of the frame, with at least five frames per side. It does not measure steering forces, throttle or brake input.

Green indicates acceleration above +1.5 m/s², red indicates deceleration below −1.5 m/s² and cyan indicates the range in between. Gray means too few continuous observations. The CSV fields `accel_m_s2` and `phase` use the same convention. The original footage and raw image coordinates are preserved.

### G meter

Replay shows the selected car's estimated acceleration on the track plane. Use **G** above the video to show or hide the camera overlay. The dot moves up while speeding up, down while slowing, and toward the direction of the turn. The trace covers the last 0.45 seconds. The outer ring scales to the car's highest measured value and stays fixed while seeking.

The meter uses the same uninterrupted observation window as the acceleration colors. The software fits the slope of the unwrapped direction of travel and estimates speed over that window. The CSV and JSON exports include these fields.

| Field | Meaning |
| --- | --- |
| `g_long` | Rate of change of speed divided by 9.80665 m/s² |
| `g_lat` | Speed times signed turn rate in radians per second divided by 9.80665 m/s² |
| `g_total` | Magnitude of the two horizontal components, excluding gravity |
| `turn_rate_dps` | Turn rate in degrees per second, positive for right turns |

The meter needs a calibrated track. It leaves gaps near stops (below 0.35 m/s), unreliable changes in direction, missed frames and manual resets. The estimates reflect the path of the tracked point. They can differ from body-mounted sensor readings, particularly during a slide. Calibration error and tracking jitter affect the values, and short peaks can be smoothed out.

### Development

To run Studio from source, install the Python dependencies in a virtual environment, make FFmpeg available on your PATH, and run `npm ci` followed by `npm run build` in `frontend`. From the project root, run `python desktop.py --open`. On a machine without the optional RF-DETR checkpoint, recovery scans are disabled. With Studio running, use `python export_session.py` or `python export_session.py recording.mov` for a self-contained offline replay and telemetry files. Each export uses a new directory under `local_data/exports/` and contains the private recording.

Recordings and results live under `local_data/users/local/`. After a successful rerun, the prior result is kept as `previous.json`. This installation uses Python 3.11 in the `rc-tracker` environment plus the local `runtime` directory. The Windows launcher sources are `windows/TrackStudio.cs` and `studio_window.py`. Run `npm ci` in `frontend` on a fresh checkout. Build with `npm run build` and refresh the browser. Restart the local service after Python changes. Source archives omit recordings, analysis results, installed dependencies, executables and model weights.

## Original RC Track Analyzer

A computer vision tool for analyzing RC car track performance using Meta's **SAM2** for object segmentation and tracking—no GPS device required.

## Motivation

Installing GPS devices on small-scale RC cars for performance overlay (like 1:1 race cars) is impractical. This project solves that by:
- Using **SAM2** to track and segment RC cars from video footage
- Supporting **side-mounted cameras** with homography transformation for birds-eye-view (BEV) conversion
- Computing trajectories, speed, and acceleration metrics
- Detecting **lap times** via a virtual start/finish line

Simply place your camera on the side of the track, mark reference points, and let the analyzer do the rest.

## Features

- **Point-and-click object selection** – Click on RC cars to track
- **Homography transformation** – Convert side-view footage to birds-eye-view
- **Start/Finish line & lap detection** – Draw a virtual line on the frame; lap times, best lap, and averages are computed automatically
- **Per-lap filtering** – View trajectory plots and animations for a specific lap
- **Kinematics analysis** – Speed, acceleration, and distance metrics
- **Trajectory visualization** – Color-coded acceleration/braking zones
- **Data export** – JSON and CSV formats for further analysis
- **Multi-user web UI** – Gradio interface with login/registration and per-user data isolation

## Independent web studio (React + FastAPI)

The new studio uses the experimental **hybrid selected-car tracker**. The original Gradio/SAM2 app remains available through `python main.py`.

```powershell
# From the repository root, with the Python environment activated
pip install -r requirements.txt
cd frontend
npm ci
npm run build
cd ..
python studio.py
```

Open **http://127.0.0.1:8000** and sign in with your existing account. The studio uses the existing `data/users.json` and each account's `data/users/<username>/videos/` library. New users can still register through the legacy app. The launcher binds to localhost only; this is a local, single-process application, not a public multi-worker deployment.

### Studio workflow

1. Import a video (up to 512 MB) or select an existing recording.
2. Pause on a clear frame and click a car. Adjust box width/height; use **+** beside Selected cars to add another car on the same frame. Selections made on another frame replace the earlier selection set.
3. Choose **Track selected cars**. Progress and cancellation are available. Tracking runs from the selected frame to the end, with independent trackers for up to six cars.
4. Scrub the timeline or play the frame preview. Boxes show observed, predicted, and candidate states. The preview targets up to 10 FPS; analysis still processes every source frame.
5. In **Scale**, mark four rectangle corners (TL, TR, BR, BL), enter dimensions in metres, and save. In **Finish**, mark two line endpoints and save calibration again.
6. Inspect the speed profile, projected trajectory, and lap times; click the speed chart to seek. Download CSV or JSON from the analysis toolbar.

Calibration and tracking results persist under `data/users/<username>/studio/<video-id>/`. Reloading a recording restores its saved results and active tracking job. No model weights, test media, or user artifacts are included in Git.

### Measurement boundaries

- Speeds are estimates from tracked image centres projected onto the track plane; this is not a calibrated ground-contact keypoint model.
- Speed uses up to five contiguous observed frames. Prediction/candidate samples and the first frame after a gap have no speed; CSV exports preserve those gaps.
- Lap timing can span a tracking gap. JSON and CSV flag estimated laps separately from gaps between two observed crossings.
- Similar cars can swap identity. Independent per-car tracking has not yet been validated as a robust multi-car identity system.
- The React studio provides hybrid tracking, tile calibration, camera and overhead replay, lap timing, G-force plots and CSV/JSON export. SAM2, second-reference-rectangle calibration and rendered MP4 exports remain in the legacy app.

### Frontend development

Run `python studio.py`, then `npm run dev` inside `frontend`. Vite proxies `/api` to the local backend. For normal use, build the frontend and let FastAPI serve it from the same origin. Run `python -m unittest discover -s tests -v` for backend/workflow checks and `npm run build` for TypeScript and production compilation.

## Quick Start

### Installation

```bash
git clone --branch experiment/multi-car-tracking https://github.com/xiw019/RC-track-metric-analyzer.git
cd RC-track-metric-analyzer
pip install -r requirements.txt
```

### Usage

**Web UI (recommended):**
```bash
python main.py
```

**With options:**
```bash
python main.py --port 8080 --model facebook/sam2.1-hiera-small
```

**CLI demo:**
```bash
# Interactive point selection
python run_demo.py --video your_video.mp4

# Pre-defined points
python run_demo.py --video your_video.mp4 --points "100,200" "300,400"
```

## How It Works

```
Video Input → Frame Extraction → Calibration → SAM2 Tracking → BEV Trajectory → Lap Detection → Metrics Export
```

### Web workspace

1. **Video & cars** — Upload or load a recording, choose **Prepare video**, then click a car in the large selection frame. Add another car when needed and choose **Track selected cars**. Selection corrections and frame-saving options are collapsed by default.
2. **Track calibration** — Mark four corners of a measured rectangle and enter its width and height. Choose **Apply calibration**. A second rectangle, map dimensions, manual coordinates, and saved calibration are optional panels. Calibration belongs to each recording; recalibrate after moving the camera.
3. **Analysis** — Choose **Build session report** to populate plots and lap timing (when a finish line exists). Switching the lap selector refreshes the plots. Use the Overview, Lap times, Detailed plots, and Export sections for the corresponding outputs.

The web workspace currently uses SAM2 tracking. The hybrid selected-car tracker remains available through `experiments/hybrid_selected_car.py`.

### Calibration example

![Calibration example](docs/example_calibration.png)

The calibration step uses two rectangles of known real-world dimensions (shown as cyan R1 and orange R2) to compute a homography transform. You also place a start/finish line (magenta) and select the object to track (red dot).

This is especially convenient for **Mini-Z** and similar small-scale RC tracks, where the interlocking track tiles are a standard **50 × 50 cm** — you can simply use the tile edges as calibration rectangles without any extra setup.

For **larger-scale RC cars** (1/10, 1/8, etc.) running on bigger tracks, the same approach works: just place physical calibration markers (e.g. tape squares or cones) at known positions on the track and measure their real-world coordinates.

### Homography transformation

![Homography transformation example](docs/homography_transformation_example.png)

The homography transforms the side-view camera footage into a birds-eye-view (BEV), correcting for perspective distortion. The grid overlay (1 m spacing) confirms that the real-world scale is preserved — objects and distances in the BEV match their actual physical measurements.

### Trajectory & metrics

![Metrics example](docs/metric_example.png)

After tracking and homography, the system produces:
- **BEV trajectory overlay** — the car's path color-coded by acceleration (green), braking (red), and constant speed (yellow), with the start/finish line marked as S/F
- **Speed profile** — speed in km/h over time
- **G-Force profile** — longitudinal and lateral G-forces over time

## Project Structure

```
rc-track-analyzer/
├── main.py                  # Gradio web UI entry point
├── run_demo.py              # CLI demo script
├── config.py                # Configuration settings
├── requirements.txt
└── src/
    ├── auth/                # User authentication
    ├── core/
    │   ├── tracker.py       # SAM2-based object tracking
    │   ├── homography.py    # BEV transformation
    │   ├── trajectory.py    # Kinematics & visualization
    │   └── lap_detector.py  # Start/finish line crossing & lap detection
    ├── ui/
    │   ├── app.py           # Gradio layout & event wiring
    │   ├── session.py       # Per-user session state
    │   ├── helpers.py       # Shared drawing/annotation helpers
    │   ├── tab_video.py     # Tab 1 – Video upload & frame extraction
    │   ├── tab_homography.py# Tab 2 – Calibration & start/finish line
    │   ├── tab_tracking.py  # Tab 3 – SAM2 object selection & tracking
    │   └── tab_results.py   # Tab 4 – Plots, lap data, animation, export
    └── utils/
        └── drawing.py       # Drawing utilities
```

## Configuration

Key settings in `config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `model_id` | `facebook/sam2.1-hiera-tiny` | SAM2 model variant |
| `resolution` | `50` | BEV pixels per meter |
| `trail_length` | `50` | Trajectory trail length (frames) |
| `server_port` | `7860` | Gradio server port |

Available SAM2 model variants (pass via `--model`):

| Model | Approx. VRAM | Notes |
|-------|-------------|-------|
| `facebook/sam2.1-hiera-tiny` | ~2–3 GB | Default – fast, good for most use cases |
| `facebook/sam2.1-hiera-small` | ~3–4 GB | Better accuracy, moderate cost |
| `facebook/sam2.1-hiera-base-plus` | ~5–6 GB | High accuracy |
| `facebook/sam2.1-hiera-large` | ~7–8 GB | Best accuracy, needs more VRAM |

## Requirements

- Python 3.8+
- CUDA-capable GPU recommended (4 GB+ VRAM for the tiny model; 8 GB+ for larger variants)
- CPU-only mode is supported but significantly slower
- See `requirements.txt` for dependencies

## Contributing

Contributions are welcome! Feel free to:
- Report bugs and request features via Issues
- Submit Pull Requests

## License

MIT License – see [LICENSE](LICENSE) for details.

## Acknowledgments

- [Meta SAM2](https://github.com/facebookresearch/sam2) for the segmentation model
- Inspired by professional motorsport telemetry systems
