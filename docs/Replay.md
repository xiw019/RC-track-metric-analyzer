# How Red gained 0.395 seconds in the final sector

[Studio home](../README.MD) · [First practice session](Practice.md) · [Measurement guide](Reference.md)

Green was quicker in the first two sectors. Red still set the fastest lap. Use these Windows 0.4.7 screenshots to find where the advantage changed hands, then decide what to try at the next practice.

The example uses [M.A.R.A Auto’s 2023 Kyosho Mini Z Cup recording in Hong Kong](https://www.youtube.com/watch?v=twyn-rsIvxg&t=26s). You can follow the exercise without importing the video. The two laps happened at different times. Each clock starts at its own crossing.

## 1. Pick two laps

![Report shows four timed laps. Red lap 2 is quickest, while Green has the strongest first sector.](showcase/SessionReport.png)

1. Open **Run overview** in Studio 0.4.12. Versions before 0.4.11 call it **Report**. In **Track metrics**, earlier called **Classification**, Red leads with **10.123 s**. Green’s best is **10.198 s**.
2. In **Lap times**, select Green’s first lap to open **Lap Analysis**. Play it slowly and check that the green marker stays on the right car.
3. Check **Red L2** in the lap list alongside **Green L1**. Set **Reference** to **Red L2**. You can also compare two laps by the same driver.

A star beside a lap marks missing observations. The ≈ symbol marks an estimated crossing. Check both crossings in the video before trusting a small margin.

**Working with a shorter clip?** If you see a recording timeline, check the floor scale and finish line. Two timed laps can still lack the distance data needed for comparison. [Check the requirements](Reference.md#read-the-gap).

## 2. Find the swing

![Green and Red at the same distance in Lap Analysis. Green gains time in S1 and S2 and loses 0.395 s in S3.](showcase/LapAnalysis.png)

The sector display subtracts Red’s time from Green’s. A negative difference favors Green. Each sector row covers that sector alone.

| Sector | Green L1 | Red L2 | Green minus Red |
| --- | ---: | ---: | ---: |
| S1 | 3.469 s | 3.630 s | −0.161 s |
| S2 | 3.352 s | 3.511 s | −0.159 s |
| S3 | 3.377 s | 2.983 s | +0.395 s |
| Lap | 10.198 s | 10.123 s | +0.075 s |

**Green gained 0.320 s in the first two sectors.** Red gained 0.395 s in the last one. That leaves Red ahead by 0.075 s. Studio calculates differences before rounding the displayed times, so subtracting two visible splits can differ by a millisecond.

1. With **Distance sync** on, drag across the speed chart to **16.9 m**. The cameras show each car at the same distance. Green arrived in **4.108 s** and Red in **4.374 s**.
2. Read the lower curve. The gap is **−0.266 s** from the start to the cursor. The highlighted S2 row shows **−0.159 s** for the entire sector. Both readings are correct.
3. Select **S3** to jump to its start. Move right until the gap crosses zero. Compare the approaches and exits in the two cameras. Check for traffic and gaps in the racing lines.
4. Turn off **Follow zoom** to inspect the selected lap at that point in the recording. Check which car the marker follows after the turn.

## 3. Check the braking points

![Telemetry shows speed, acceleration, lateral G and time gap at the same 16.9 m position.](showcase/DistanceTelemetry.png)

In **Lap Analysis**, set the cursor to **16.9 m** and enable **Lat G** and **Long G**. The same point stays selected. Green is moving at **14.9 km/h** and Red at **14.3 km/h**. Green is faster here, yet the gap later moves in Red’s favor.

Bars on **Racing lines** and triangles on the speed curve mark where each lap starts to brake. While it brakes, the racing line turns from yellow to red, and red is the hardest. The **Braking points** table lists the points of the focus lap and how much earlier or later they are than on the reference lap. Select a row to move the cars there.

Choose a corner under **Jump to corner**. Compare where the speed starts falling, the minimum speed and where it rises again. A driver who slows earlier may still carry more speed onto the next straight. The video shows motion and cannot distinguish lifting off from applying the brakes.

Two laps suggest a question to investigate. Record more laps to test it.

## 4. Build an ideal lap

In **Run overview**, choose **Green**. The **Sector potential** table shows that Green’s quickest S1 came from lap 2. The quickest S2 and S3 came from lap 1.

| Green | Time |
| --- | ---: |
| Best recorded lap | 10.198 s |
| Ideal lap combining the quickest sectors | 10.010 s |
| Potential gain | 0.188 s |

Green’s ideal lap is quicker than Red’s best recorded lap. Green has yet to put those three sectors together in one pass. For the next session, try to repeat the entry from lap 2 without giving up the exit from lap 1.

Keep the camera and finish line fixed. Record at least four crossings to get three complete laps. Check those laps in **Run overview** and choose **Compare laps** to overlay the passes.

## 5. Check the records

Choose **Report → Save session** and use a name you can recognize, such as **Hong Kong · First gate**. Reopen it under **Sessions → Saved sessions**. Return to the working recording before moving the finish line or exporting results.

### Why the two examples give different gaps

The [timing exercise](Practice.md#hong-kong-race-example) uses a camera line without a floor scale. This walkthrough uses a calibrated map and a different finish line. Each line starts the lap at a different point on the straight. Coordinates are approximate pixels from the upper left of the uncropped 1920 × 1080 clip.

| Reading | Calibrated example in 0.4.7 | Earlier timing exercise |
| --- | ---: | ---: |
| Point A | (802, 724) | (1020, 680) |
| Point B | (1026, 959) | (1275, 935) |
| Green lap 1 | 10.198 s | 10.278 s |
| Red lap 2 | 10.123 s | 10.120 s |
| Gap | +0.075 s | +0.158 s |

To try the calibrated setup, follow the [clip and car selection instructions](Practice.md#hong-kong-race-example). Keep the floor grid and check a rectangle seven tiles across and six deep, measuring 3.5 m by 3 m. Use the first pair of endpoints above. The cut, grid fit and line placement can all affect the times.

### Read a sample export

Choose **Export → Lap times** in the analysis header. These are the two laps from the calibrated example, shown side by side with times rounded to milliseconds.

| CSV field | Green | Red |
| --- | ---: | ---: |
| `lap_number` | 1 | 2 |
| `start_frame` | 83 | 899 |
| `end_frame` | 694 | 1506 |
| `lap_time_s` | 10.198 | 10.123 |
| `estimated` | 0 | 0 |
| `missing_frames` | 14 | 1 |

Both laps have missing positions, yet Studio observed both crossings for each car. The location of a gap matters. In **Export → Frame data**, check `observed` before reading `speed_kmh`. A blank speed is different from a stopped car.

[Read the export field guide](Reference.md#exports) · [Repeat the first session](Practice.md) · [Back to Studio](../README.MD)
