# How Green lost a 0.378 second lead

[Studio home](../README.MD) · [First practice session](Practice.md) · [Measurement guide](Reference.md)

Green carried more speed at the halfway point. Red still set the faster lap. Use the four tabs in **Track Metric** (called **Replay** in Windows 0.4.3) to work out where the gap changed and what to practice next.

These are screenshots of Windows 0.4.3 displaying a saved analysis of [M.A.R.A Auto’s 2023 Kyosho Mini Z Cup recording](https://www.youtube.com/watch?v=twyn-rsIvxg&t=26s). You can do the exercise from the charts alone. The laps took place at different times, so the gap compares elapsed times from each lap’s own start.

## 1. Pick two laps

![The Laps table ranks Red first at 10.112 seconds and Green second at 10.187. The bars below show Green’s two laps.](showcase/Laps.png)

In **Laps**, choose **Green** and select the first bar. Under **Compared with**, select **Red, lap 2**. For a solo run, choose another lap by the same driver.

| Reading | Green | Red |
| --- | ---: | ---: |
| Best lap | 10.187 s | 10.112 s |
| Top speed | 24.1 km/h | 23.8 km/h |
| Maximum G | 2.21 g | 2.05 g |

**Who won the speed comparison?** Green had the higher sustained top speed, but Red finished the lap 0.075 s sooner. The rankings require a peak to last at least 0.1 seconds. The live telemetry panel can show a higher, shorter peak.

Only two laps per car are available here. The empty cells are expected. The consistency score requires three clean laps, and the best five average needs five laps.

## 2. Find the swing

![The timing strip compares three sectors. Green gains in sectors 1 and 2, then loses time in sector 3.](showcase/Sectors.png)

Select **Sector 2** to pause at its start. **Now** shows the cumulative gap at the current frame. Each sector card shows the difference over that entire sector. In this view Green is 0.159 s ahead at the paused frame.

| Sector | Green’s time | Difference from Red |
| --- | ---: | ---: |
| 1 | 3.466 s | −0.163 s |
| 2 | 3.355 s | −0.150 s |
| 3 | 3.367 s | +0.387 s |

**Start with sector 3.** Green gained roughly 0.313 s over the first two sectors. A loss of 0.387 s in the last sector erased the advantage. Studio rounds each displayed time separately, so adding the visible values can differ from the lap total by a millisecond.

![At the midpoint of Compare, Green is ahead by 0.378 seconds. The lower curve rises sharply between turns 6 and 7.](showcase/Compare.png)

1. Open **Compare**. The horizontal axis follows distance around a common reference lap. The upper lines show speed. The lower line shows Green’s elapsed time minus Red’s.
2. Drag to **20.04 m**. At this position Green is traveling at **14.9 km/h** and Red at **13.8 km/h**. The gap reads **−0.378 s**.
3. Follow the amber line from **T6** to **T7**. It climbs through zero. By the finish the gap reads **+0.075 s**, a loss of **0.453 s** from the midpoint.
4. Choose **Show frame** at the start of that climb. Step through the turn using **←** and **→**. Check the car’s name, nearby traffic and the exit line before attributing the loss to driving technique.

The chart compares speeds at a shared distance. The camera shows the actual video frame of the selected lap. A small difference between chart speed and frame speed is possible because the chart smooths and samples each path.

## 3. Check the braking points

![Seven corners in the Braking tab. Green’s two dots are close together at T2 and widely separated at T3.](showcase/Braking.png)

In **Braking**, read each card from left to right. Farther left means the car began slowing earlier. Each dot marks a lap, and the vertical lines indicate the averages.

* **T2** and **T3** both show an average of **1.3 m** before the corner. At T2 the dots nearly overlap. At T3 they are far apart. The same average hides two different driving patterns.
* **T7** shows closely grouped dots and an average minimum speed of **7.3 km/h** for Green. Compare the approach and exit with Red. A repeatable point can still cost time.

Studio infers slowing from video. Lifting off and applying the brakes can look alike. Two laps are enough to choose a turn to investigate. Record more laps before deciding whether a change works.

## 4. Build an ideal lap

![Green’s ideal lap takes sector 1 from lap 2 and sectors 2 and 3 from lap 1](showcase/Consistency.png)

In **Consistency**, select the first sector of Green’s ideal lap. Windows 0.4.3 opens lap 2 at the start of that sector. Choose sector 2 to return to lap 1.

**3.277 + 3.355 + 3.367 = 9.999 seconds.** That is 0.188 s quicker than Green’s best complete lap. The ideal lap combines different passes. Green’s recorded personal best remains 10.187 s.

For the next practice session, keep the camera and finish line fixed. Record at least four passes to get three complete laps. Try to repeat the quicker first sector while holding the exit speed through T7. Compare the spread of clean laps as well as the single best time.

## 5. Check the records

![The telemetry panel shows speed, lateral acceleration and an appearance match at frame 1407](showcase/Telemetry.png)

Open **More data**. In this frame, Green is traveling at 18.6 km/h with a longitudinal reading of +0.03 g and a lateral reading of +1.28 g. A car can turn sharply while barely changing speed.

**Check identity before exporting.** The panel reports 99.4% coverage and one match after a gap. Choose **Review F1407** to inspect the return. Watch the body color on either side of the interruption. Use the gap arrows to inspect other uncertain stretches.

### Why the two examples give different gaps

Both examples use the Hong Kong start. They use different finish lines, so their laps begin and end at different moments. The positions below are approximate pixels on the first frame of the uncropped 1920 × 1080 clip, measured from the upper left.

| Reading | This replay | [Timing exercise](Practice.md#hong-kong-race-example) |
| --- | ---: | ---: |
| Point A | (802, 724) | (1020, 680) |
| Point B | (1026, 959) | (1275, 935) |
| Green lap 1 | 10.187 s | 10.278 s |
| Red lap 2 | 10.112 s | 10.120 s |
| Gap | +0.075 s | +0.158 s |

To try the calibrated setup, follow the [clip and car selection instructions](Practice.md#hong-kong-race-example), keep the floor grid and check a rectangle seven tiles across and six deep. This view used 3.5 m by 3 m. Place the line at the first pair of endpoints in the table. Small differences in the cut, grid fit or line placement can change the readings.

### Read a sample export

In **Car records**, choose **Laps CSV**. Here are the first laps from the **camera timing exercise** on CPU, shown side by side with times rounded to milliseconds.

| CSV field | Green | Red |
| --- | ---: | ---: |
| `lap_number` | 1 | 1 |
| `start_frame` | 72 | 118 |
| `end_frame` | 689 | 893 |
| `lap_time_s` | 10.278 | 12.922 |
| `estimated` | 0 | 1 |
| `missing_frames` | 1 | 6 |

Green has a missing frame, yet both crossings were observed. Red’s starting crossing was estimated. The location of a gap matters when you decide whether to trust a time.

Use **Path** for one car’s trajectory or **Export → Frame data** for all cars. In the frame CSV, check `observed` before analyzing `speed_kmh`. The camera timing exercise has no floor scale, so its speed column is empty. [See the export field guide](Reference.md#exports).

[Back to Studio](../README.MD) · [Repeat the first session](Practice.md)
