# Your first practice session

[Studio home](../README.MD) · [Replay walkthrough](Replay.md) · [Measurement guide](Reference.md) · [Hong Kong race example](#hong-kong-race-example)

Start with one question. **Which car carried more speed through the hairpin?** You will choose a short interval, check the floor scale and compare the cars at the same spot.

The illustrations use White and Red. The separate race example uses Green and Red from a real recording. In your footage, use whatever names help you recognize the cars.

## 1. Video

![A landscape phone on a tripod covers the circuit](../frontend/src/guide/images/phone.webp)

Raise the tripod until a car stays visible behind the closest barrier. Leave room around the outside turns. Lock the viewpoint and record the same car crossing the near straight three times. Keep filming a little past the last crossing.

Drop the clip on Studio. In Windows 0.4.4, open **Guide** to revisit these steps. The Mac 0.4.2 app includes the earlier guide. Choose **Import and follow along** on the welcome screen or **Guide me on my video** with a recording open.

**Check your shot.** Can you see both sides of the straight and the seams at the far end? If a bridge hides the cars, plan to time them just beyond it.

## 2. Scale

![Automatic grid practice with the marked tile and the crossing target](lessons/Scale.png)

In the guide, drag the blue ring onto the amber cross. You can also select the ring with the keyboard and press Enter. Switch from **Camera** to **Overhead**. The same tile looks smaller in the distance in the camera view and square in the overhead view.

In **Track**, wait for the map. Compare a nearby tile and a distant one against the grid. If a square covers two tiles, the speed scale will be wrong even if the grid lines look straight.

* **Good fit.** Choose **Looks right, choose cars**.
* **One point misses a seam.** Choose **Adjust the grid**. Drag the point to the crossing. Press Esc during a drag to cancel it. Review the fit and save.
* **No grid.** Mark the top left, top right, bottom right and bottom left corners of a rectangle. For four tiles across and three down, enter **4** and **3**. At 50 cm per tile this is **2 m by 1.5 m**. Choose **Map my track**.
* **Other surfaces.** Use **Enter a size** for a rectangle with known dimensions in meters. If you only need timing, select **Skip, laps only**. Use a fixed camera for this option.

**Check the result.** The selected square should line up with the same tile on both sides of the view. A barrier can appear offset because its top sits above the floor.

![A measured tile sits between the parallel seams on the overhead map](showcase/Overhead.png)

## 3. Cars

![White and Red are selected. The dashed box over the purple car shows an unselected candidate.](lessons/Cars.png)

Set the interval before choosing cars. For a quick test, pause at the first clear frame and choose **30 s** under **Analysis range**. For a precise interval, mark the first frame with **I** and the last with **O**. Both endpoints are included. The time fields also accept seconds or a frame such as `F120`.

**Example with a five minute recording.** Suppose the first clear pass occurs at 01:13. Set the start to `01:10.000` and the end to `01:40.000`. Choose **Preview range**. Count passes in the same direction and extend the selection through a third pass to compare two complete laps. Changing the first frame clears the car boxes after confirmation.

In **Cars**, choose **Follow this car** for the white car and the red car. Name them **White** and **Red**. Leave the purple car out. Draw a tight box around a missed car if needed. Confirm the button reads **Follow 2 cars**, then press it.

**Check the selection.** Each name belongs to one car. Look for a frame where the cars separate if boxes overlap. Studio can follow up to six cars.

## 4. Finish

![The endpoints A and B span only the lane on the near straight](lessons/Finish.png)

With a map, select **Place the line** while Studio follows the cars. If you skipped the scale or tracking has finished, open **Track** in **Track Metric** and select **Move the finish line**. Without a map, Studio opens the camera view. Drag from the inside edge to the outside edge of one lane. Adjust A and B, then choose **Save finish line**.

The first pass starts the clock. The second pass in the same direction completes the lap. The third gives you another lap to compare. A line across two lanes can register unrelated passes. Move it and save again to recalculate without repeating detection.

## 5. Track Metric

![The hairpin lines up with a low point on the practice speed curve](lessons/Replay.png)

In the updated **Guide**, choose **Straight**, then **Hairpin**. Drag the white marker along the chart. The dot on the map follows it. The curve illustrates relative speed on a rendered track. It contains no measurements from the Hong Kong race.

For your own clip, use **Laps** to choose a lap and **Compared with** to select a rival. On Windows 0.4.4, drag across **Compare** to see the two speeds at the same distance. Choose **Show frame** to inspect the video. The Mac 0.4.2 build supports the comparison chart and lap playback. Use the video timeline to inspect individual frames there.

Read the speed and gap together. A car may be quicker at the apex but lose time on the exit. If the gap grows from +0.050 s to +0.180 s through a turn, the selected car lost **0.130 s** in that section. Check the video before blaming the line. Traffic or a tracking error could explain the change.

## Hong Kong race example

Source footage by [M.A.R.A Auto](https://www.youtube.com/@maraauto). Watch the [2023 Kyosho Mini Z Cup in Hong Kong](https://www.youtube.com/watch?v=twyn-rsIvxg&t=26s) from **00:26.18 to 00:53.06** in the Wide Touring A Main. The repository contains no copy of this race video.

1. Use a local copy you have permission to analyze. For the original 1920 × 1080 recording at 60 fps, try **F1571** through **F3183**. If your copy begins elsewhere, locate the start visually. The separate test clip below has 1,614 frames after import and begins at **F0**.
2. On the starting grid, name the green car **Green** and the red car farther right **Red**. In the test clip their centers were near **(1281, 768)** and **(1813, 563)** in pixels from the upper left. Verify the paint before trusting the coordinates.
3. To reproduce the timing check, skip the floor scale. Enable **Find cars again after a gap** and **Double-check gaps** in **Settings**. Follow both cars, then open **Track** in Replay and choose **Move the finish line**. On the first frame, draw the line from approximately **(1020, 680)** to **(1275, 935)**. These positions apply only to the uncropped test view.
4. Around **00:34** in the source video, watch the green car alongside another car and the red car near a moving pole. Step through the encounter. A visible box can still be following the wrong car.

### What we measured

Windows 0.4.3 produced the same rounded times on CPU and an RTX 5090 for this local clip. The times are examples. Different cuts, finish lines and selections can change them.

| Car | Lap 1 | Lap 2 | Best |
| --- | ---: | ---: | ---: |
| Green | 10.278 s | 11.621 s | 10.278 s |
| Red | 12.922 s (Est.) | 10.120 s | 10.120 s |

**Which lap won?** Red lap 2 was 0.158 s quicker than Green lap 1. Selecting Green as the lap to show gives a positive gap. Reverse the selection to reverse the sign.

**Why is Red lap 1 estimated?** A crossing fell between reliable observations. Try moving the gate to a visible section. Compare the new timing with the original export.

**Want to compare corners?** Add a floor scale and set the line on the map. Timing alone cannot supply speed, sectors or a distance chart. The [calibrated replay](Replay.md) uses another finish line on the same straight. Follow its charts to find where Green lost the lead and [compare the two timing setups](Replay.md#why-the-two-examples-give-different-gaps).

[Return to Studio](../README.MD) · [How measurements work](Reference.md)
