# How to read a session

[Studio home](../README.MD) · [First practice session](Practice.md) · [Replay walkthrough](Replay.md) · [Tracking gaps](#tracking-gaps) · [Speed and acceleration](#speed-and-acceleration) · [Exports](#exports)

A fixed camera and a finish line are enough to time laps. Add a floor scale to compare speed through a turn. Before drawing conclusions, check the selected car in the video at each crossing and after any close pass.

## Choose the right view

| Question | Where to look | What to check |
| --- | --- | --- |
| Which lap was quickest? | **Run overview → Lap times** | Select the fastest row. Check both crossings if you see the ≈ symbol. |
| Where did I lose time? | **Lap Analysis** | Read the change in the gap from entry to exit. |
| Did I slow down earlier? | **Lap Analysis → Speed** | Compare where each speed curve starts falling. |
| Can I repeat my best lap? | **Run overview → Sector potential** | Check which laps supplied your best sectors. |
| Did the names swap? | **Run overview → Recorded video** | Watch the paint on both cars before and after contact. |

These paths follow Windows 0.4.11. For the detailed **Laps**, **Compare**, **Braking** and **Consistency** tabs, open **All tools → Session details**.

### Read the gap

Choose the lap you want to study first. In **Lap Analysis**, choose the other lap under **Reference**. Studio subtracts the reference time from the selected time at the same position on the circuit. A positive value means you took longer to get there.

Suppose your gap is +0.300 s entering a bend and +0.100 s leaving it. You gained **0.200 s** through that bend and still trail by **0.100 s**. In **Lap Analysis**, the curve can fall while the total gap stays positive. In **All tools → More data**, the comparison map uses blue for local gains and amber for losses. White diamonds mark braking points. [Follow the sector changes in a real lap](Replay.md#2-find-the-swing).

Without a floor scale, compare the complete lap times in the recording timeline. With a scale and enough observations, you can see how that gap changed along the way.

To set the distance axis, Studio uses the fastest lap with clear crossings, speed readings and more than 90% observed coverage. Choosing another lap under **Reference** changes the comparison while keeping that axis. It divides the path into three equal distances. Both cars use those boundaries. If a lap has a time but no comparison chart, check that it covers at least 90% of the reference path and has observations in at least 60% of its frames.

### Understand the rankings

* **Best lap** includes estimated crossings. Open the winning lap and check the line before relying on a narrow margin.
* **Clean laps** contribute to the average and consistency score. Studio excludes times at least 7% above the car's median from those calculations. A median of 10.000 s puts the cutoff at 10.700 s. The score requires at least three clean laps.
* **Ideal lap** combines the quickest sectors for that car. A 3.2 s first sector, 3.4 s second sector and 3.1 s third sector give 9.7 s, even if they came from three different laps.
* **Top speed and maximum G** must last at least 0.1 s to qualify for the rankings. A brief spike can still appear on a chart.

## Check the floor scale

The automatic grid assumes 50 cm tiles. First check the number of spaces between seams. A grid that skips every other seam can look straight and still produce the wrong speed.

1. Pick a clear frame and find a rectangle covering at least three tiles along each axis if possible. Mark its corners clockwise from the top left. Four corners along an edge define three tile intervals.
2. For a more detailed fit, use **Find seams from corners**. Inspect the nearest and farthest intersections. Drag a mark onto a crossing while keeping its row and column. Press Esc to cancel a drag or choose **Undo move** afterward.
3. In **Edit points**, the top left corner is (0, 0). Use 12 to 96 points spread across the view. Choose **Preview fit**, **Keep changes** and **Fit & apply**. You can still return to the original preset.

**What does RMS mean?** Studio leaves out one floor mark at a time and predicts its position using the others. The validation RMS summarizes these errors in centimeters. A 2.5 cm result describes the grid fit. Vehicle positions and speeds have additional uncertainty. Raised barriers and car roofs may appear offset because the map represents the floor.

**What if straight seams look curved?** Studio tests a radial correction against the floor marks. For a separate lens profile, print the 10 × 7 square checkerboard on A4 landscape and mount it flat. Use the same lens, zoom, stabilization, resolution and frame rate. Keep the camera fixed and move the whole board from the center to the edges for 10 to 25 seconds. Vary distance and tilt. The solver needs at least ten usable views. A saved board profile takes priority over the floor estimate. Its error is in pixels.

**Why is Studio following activity beside the track?** When you first map a track, Studio looks for a dark RCP mat and red and white rails. It applies an outer boundary when it finds a clear outline. Check the outline in the overhead view. If detection fails, tracking stays unrestricted.

Open **All tools → Track → Track limits** to drag the points or choose **Detect boundary** to preview a new outline. Use **Clear** to draw your own. Click inside the outline to exclude islands, pits or adjacent lanes. Save the limits and run tracking again. To turn limits off, choose **Clear** and then **Remove limits**. Changing the floor geometry or lens profile clears the limits.

## Tracking gaps

A coverage score tells you how often Studio recorded a position. It cannot tell you whether the name stayed on the right car. Watch the first close pass at reduced speed. If the car cards show different paint afterward, inspect both paths before using their lap times.

| Setting | When to use it | What happens |
| --- | --- | --- |
| **Find cars again after a gap** | A car vanishes behind a bridge | The detector checks likely positions. During a long gap it samples every eighth frame and checks motion, appearance and competing matches. |
| **Double-check gaps** | You have clear frames on both sides of a gap | Optical flow checks the path forward and backward. Unconfirmed positions stay blank. |
| **Tell similar cars apart** | Two or more cars share similar paint | Use more than five seconds of footage. Studio learns from isolated views in this recording and checks whether it can distinguish the cars. If examples are scarce or ambiguous, regular tracking continues. Detector weights stay unchanged. |

In **Settings**, leave **Processing** on **Automatic** for the initial device check. **Graphics chip** uses supported acceleration for detection. Windows requires the optional NVIDIA pack. Apple silicon uses Core ML. Choose **Processor only** to run on CPU. Video decoding, motion tracking and telemetry still use the CPU with GPU detection enabled.

For a single car, use **Reselect car** when it reappears. Resuming keeps earlier positions and starts a fresh speed window. Use **Run overview → Save session** before running tracking again. A new analysis replaces the working result. Reopen named copies from **Sessions → Saved sessions**.

### Why a lap can have a time and no speed

Two consecutive crossings in the same direction complete a lap. If a car disappears near the finish, Studio joins its last and next reliable positions. When that segment crosses the line, Studio assumes constant speed along it and estimates the crossing time. Both laps that share the crossing carry an estimate marker, shown as ≈ in **Run overview** or **Est.** in the detailed tools. Studio infers at most one crossing per gap and never extends a path beyond its observations.

The missing speed readings stay blank. Move the line to a more visible straight and save it to time the existing paths again. A display with three decimal places can suggest more precision than the recording supports. At 60 fps, frames are about 0.017 s apart.

## Speed and acceleration

The recording in **Run overview** shows a fading trail over the last 0.8 seconds. For additional controls, open **All tools**. Select **All car trails** in **Overlays** to see the other cars. On the overhead map, read the legend before interpreting a color.

* **Speed** uses red, yellow, blue and green in order of increasing speed. A common scale lets you compare cars. A fast car can still be slowing down.
* **Trend** shows acceleration above +1.5 m/s² in green, deceleration below −1.5 m/s² in red and the range between them in cyan. Gray marks a missing reading.
* **Lap comparison** uses blue and amber for changes in the time gap. Switch back to the speed legend to read the pace of one car.

Speed uses up to five frames. Acceleration comes from the slope of speed over roughly 0.18 seconds on either side of a frame. Gaps, alignment failures and manual corrections interrupt this window. Braking points describe motion seen in the video. The camera cannot read the driver's inputs.

### G meter

The dot shows the force a driver would feel. It moves up as the car slows, down as it gains speed, right in a left turn and left in a right turn. The numbers and exports keep the sign of the car's own acceleration, so a right turn is positive. The short trace covers up to 0.6 seconds. Near a stop, below 0.35 m/s, direction is unreliable and the meter can go blank. During a slide the tracked path can differ from the direction the car faces.

| Export field | Meaning |
| --- | --- |
| `g_long` | Change in speed per second divided by 9.80665 m/s² |
| `g_lat` | Speed times signed turn rate in radians per second divided by 9.80665 m/s², positive for right turns |
| `g_total` | Magnitude of the two horizontal components, excluding gravity |
| `turn_rate_dps` | Turn rate in degrees per second, positive for right turns |

## Exports

Choose **km/h** or **mph** in the analysis toolbar. From the working recording, open **All tools** to export. Exported speeds stay in km/h. Missing values are different from zero. A blank speed means the measurements did not support a reading.

* **Export → Lap times** or **Car records → Laps CSV** lists completed laps for all cars.
* **Path** saves one car's trajectory. The download beside an individual lap includes its closing frame. In the full path a shared crossing belongs to the next lap.
* **Export → Frame data** saves CSV. **Full analysis** saves JSON. Pixel coordinates refer to the original frame. Keep the source footage so you can verify an unusual reading later.
* **More data → PNG** saves the current overhead map and legend.

[Read a sample lap export](Replay.md#read-a-sample-export) · [Try the Hong Kong example](Practice.md#hong-kong-race-example) · [Return to Studio](../README.MD)
