# Your first practice session

[Studio home](../README.MD) · [Replay walkthrough](Replay.md) · [Measurement guide](Reference.md) · [Hong Kong race example](#hong-kong-race-example)

Start with one question. **Which car carried more speed through the hairpin?** You will choose a short interval, check the floor scale and compare the cars at the same spot.

The illustrations use White and Red. The separate race example uses Green and Red from a real recording. In your footage, use whatever names help you recognize the cars.

## Automatic practice timing

Live timing on Windows is experimental. Use a powerful computer and test the setup with one car. Live detection runs on the CPU. A dedicated GPU with CUDA helps supported offline tracking. Slow input or processing can miss crossings.

1. Open a Session and choose **Live run**. You can also use **New run** or **Live camera**. Select **All cars** for automatic admission or **Selected cars only** to time cars you click. **Keep video** starts at **No · data and racing lines only**. Studio then saves the timing data, the racing lines and one overhead picture of the track. **No · data and car photos** also keeps one representative crop per Stint when available. Choose **Yes · while cars drive** or **Yes · all video** to keep footage as well. Leave the name blank for the next numbered Run.
2. Read the warning and confirm. **Open camera** creates the Run and previews the picture. Secure the camera above the entire circuit with the 50 cm seams visible. Studio recognizes the track from the first usable picture. For a preview without a Run, choose **Manual recording** instead.
3. Check the metric reference beside the moving picture. Draw **Track area** if necessary, then choose **Find cars**. You do not need a finish line. Studio shows **Choosing a finish line…** until one car completes a circuit, places the line at the entry of the longest straight and counts the laps driven so far. To use your own line, choose **Finish line** and click both ends across one lane, before you start or while Studio uses its own line. Your line replaces it and the laps are measured again. When the same Windows camera sees the same view, Studio can reuse a saved finish. If **Track not recognized** appears, choose **Try again** after moving the camera or **Set up track manually** to mark the area and finish. Lap times and lap counts still work. The overhead map, speed, distance, acceleration and G-force need a recognized track.
4. Watch **Overview** as cars arrive and leave. In selection mode, click a highlighted car in either view or use its numbered button. Timing starts at the first valid crossing after admission. Select again after a departure or identity loss. In **Lap Analysis**, choose up to six completed laps while timing continues. Compare speed by elapsed time. Overlay paths only from the same view.
5. A sustained change to a detected view pauses timing. Choose **Try again** and check the finish. Previous laps remain in the Run. A manual setup without a detected map needs your supervision.
6. Choose **End run**. Inspect the results or return to the Run list and choose **Open run** later. The same view opens from a tracked recording. Use **Practice history** for identity corrections. A Stint covers one car's attendance in the Run.

**Timing board (development build).** Once automatic timing starts, choose **Timing board** for large lap times. Each card covers the current Stint. **Check identity** flags an uncertain assignment. **Out of view** means the car was missing in the latest picture. Only a closed absence appears in **Recent exits**. A returning car can appear there more than once. Choose **Back to camera** or press Escape to pick another car. You can end the Run from either view.

**Identifying cars (development build).** In **All cars**, the number in parentheses counts visible cars whose identity is still being checked. Other cars keep their times. Wait for the car to resume under its original number or appear with **Check identity**. If you end capture while a confirmed return is being checked, look for its separate Stint in **Practice history**. In **Selected cars only**, you still choose each returning car yourself.

**Review during capture (development build).** Choose **Session laps** from the camera or timing board to browse completed laps from this Session. Use **Older laps** or **Newer laps** to move between pages. The list stays in place as cars cross the line. Choose **Latest laps** to refresh. The Stint start time is measured on the recording clock.

Select a lap for inline playback. A lap can appear before its video file finishes saving. Check again later if the clip is unavailable. Escape closes the video and returns focus to the lap. Press Escape again to return to the previous view. The live status and end button stay available. End capture before correcting identities or deleting photos.

**Last timing save** shows local time at the last successful timing write. It can stay unchanged while the track is empty. Check camera warnings separately. If the camera stalls or Studio loses contact with the service, the board hides live times until fresh data arrives. **Free disk space** refers to the drive holding the timing database. A separate photo limit can stop new photos while timing continues.

**If timing stops.** In the development build, a storage failure can stop automatic timing even while the camera is connected. Choose **End run** or **Close** if still shown. Review the laps that reached storage, then choose **Back to runs** to refresh the Session. Recent measurements may be missing. Check free space and write access before opening the camera again. If Studio could not confirm the result of closing the camera, check **Run data** before starting another Run. A video-only warning means timing continues without video.

**Limit saved photos.** In the development build, choose a photo or video timing mode before opening the camera, or open **Vehicle library** after timing. Choose **Car photo limit**. The count includes saved car photos across all your Sessions on this device, including items in Trash. The default is **Unlimited**. Choose **Set a limit**, enter a whole number from 0 to 1,000,000 and choose **Save limit**. Zero pauses new photos.

Lowering the limit keeps existing photos and training labels. Once full, Studio skips new Stint photos and can still improve the photo of a Stint that already has one. A live notice appears after the first skipped photo. Timing and recording continue. The number applies to saved photos only. Video files have separate storage needs, and Studio may still show a preview from a video. To resume saving new photos, raise the limit, choose **Unlimited**, or delete individual photos until the count is below the limit. Skipped photos are not backfilled.

In the development build, end timing and open **Vehicle library** in the Session. Use **New identity** or the pencil beside a numbered car. Named identities are available for manual assignment in other Sessions on this device. Photos and lap totals reflect the current Session. Drag a photo onto a car, or select multiple Stints and choose **Assign**. All completed laps in each selected Stint follow the car in Run data. This preserves the original times and does not reconstruct missed laps. Use **Undo assignment** before refreshing or leaving the page to restore the most recent change, including review status and training consent.

**Compare cars after timing.** In the development build, open **Session dashboard**. Each car shows its Stint count, completed laps, fastest lap and average lap time in seconds. A dash means no completed laps. Choose a Run or car, or select **Check identity or interruption** to narrow the list. The totals use only the matching Stints. Expand a car to find a lap. If the car is wrong, reassign the Stint in **Practice history** or **Vehicle library**. The dashboard updates immediately, including after **Undo assignment**.

Choose a lap to replay saved practice video. A complete lap plays across consecutive files. When part of a lap is missing, choose each available part separately. The times indicate elapsed seconds from the start of the lap. Data-only laps still count. Press Escape to return to the lap.

Two Stints that overlap in one Run cannot belong to the same car. If a batch conflicts, none of it moves. Older data-only Stints can still be assigned using their Run and Stint numbers.

**Teach local ReID** by assigning photos or selecting correctly grouped Stints and choosing **Confirm current identities**. Include different angles of each car. After two different cars have training photos, select a suggested Stint and check the image before choosing **Accept suggestion**. A suggestion alone cannot move laps or become a label. Change a wrong assignment or choose **Remove from training** to exclude the photo while keeping its lap ownership.

**Check a saved photo** by selecting one completed Stint in **Vehicle library**. Check the car, Run, Stint number and training status. **Captured at** shows the exact sample time on the input clock, rounded to milliseconds. An older photo may only show **Stint start**. A confirmed photo can fall outside the current training set as newer examples arrive.

Open **Photo source** to see which track segment supplied the picture. If a car disappears and returns, segment 2 starts when the tracker resumes the Stint. A local camera is identified by an opaque device ID. A network source shows **Video stream**. The label shows whether you confirmed the current car or assigned the photo to another car. The descriptor version identifies the feature extraction code. The training version can be newer than the version available at capture.

**Delete a saved photo** only if you want to discard the image permanently. End timing, select one Stint, choose **Delete saved photo…**, check the car and image, then choose **Delete permanently**. Press Escape to cancel. This removes the stored crop and its training label, including any use in other Sessions. The car, lap history, measurements and original recordings stay. **Undo assignment** cannot bring the photo back. Older versions may show a fresh preview from the original video after a downgrade. To keep the photo and withdraw its label, choose **Remove from training** instead.

Open **Photo pairs in this session** to check your examples. Confirm two Stints of the same car to make one same-car pair. To compare different cars, confirm Stints recorded together in one Run. They must share at least one measured timestamp, even if the saved photos come from different frames. Each pair counts once. Removing a photo from training or undoing a correction updates the counts. The counts measure sample availability. If counting times out, the library still uses the photos and you can continue editing assignments.

Labels stay on this device. The library refits its classifier from the latest eight confirmed photos per car for up to 32 recently confirmed vehicles. Counts show usable training photos in that window. Older assignments need explicit confirmation. Data-only Stints and legacy video previews have no stored crop for training. Suggestions apply to completed Stints in the library. Live tracking and timing continue independently.

**Choose where photos apply.** Open the pencil beside a car in **Vehicle library**. Turn on **Use this car’s confirmed photos across sessions for local ReID** to include its confirmed examples from other Sessions on this device. The editor starts with this option off for new names. Previously named cars keep their old behavior until you turn it off. With it off, each Session uses its own photos for this car. You can still assign the car by name in any Session. Saving the setting leaves photos, assignments and laps intact.

**Change a body shell before recording the next outing.** End timing, open **Vehicle library** and click the pencil on the existing car. Give it a name if needed. Select **This car has a new body shell**, check the name and version, then choose **Confirm shell change**. This change applies across all Sessions on this device and cannot be undone. Cancel if you only meant to correct a photo.

The new shell starts with the next newly recorded Stint. All Stints already recorded for that car show **Previous shell**. Their photos, assignments and laps remain available. They no longer train this car, appear on its cover or identify it when it returns. Confirm fresh photos to teach the new appearance. **Undo assignment** still restores lap ownership and leaves the shell version unchanged.

Check the numbers after close passes, long gaps or camera movement. Similar paint can cause duplicate numbers or incorrect matches. A missing observation can invalidate a lap. Use a supervised test before relying on this feature at the track.

### Reuse a finish in Live Run

After you draw a valid finish or confirm a projected one, Studio remembers it for that camera. The next Run recognizes the track by itself and uses the line once the camera view is verified. To draw a replacement, clear **Reuse saved finish if the view matches** and choose **Detect again**. The replacement becomes the default once timing starts. If the track area is missing, draw it before timing can begin.

Sessions pinned to the same map revision share their latest confirmed line for each camera. Without a pinned revision, the default belongs only to the current Session. Changing the angle requires checking the proposed alignment or drawing a new line. After a lost view, choose **Try again**.

## Recognize a track

Calibrate each recording first. In the Session, choose **Identify track** and select a clear view. If you have no suitable map, choose **Use as session reference**. Select another recording. Studio compares the calibrated floor with that reference and your published maps. Older vector maps need a distinctive matching outline.

Look for the same hairpin, island ends and barriers across the image. Green marks show the reference projected into the current view. Cyan marks show observations and red marks show disagreements. Check the yellow finish if present. Even a small check residual can hide a shift by one tile. Choose **Confirm match** only if the landmarks agree. The Session keeps its existing map. A match alone does not combine laps.

During live setup a confirmed finish can serve as a reference. When a new view looks familiar, check the overlay before reusing a visible finish. If the layout has changed, choose **Decline match** and draw the finish yourself. If there is no clear match, use manual alignment for a recording or mark the live track again. Studio pauses timing if it loses a detected view.

## Record with a Windows camera

Choose **Manual recording** to record one Run. Studio can use a built in camera or a USB camera that Windows exposes through DirectShow. Mount it above the track. Keep the camera still and include the full circuit.

1. Create or open a Session. Choose **Live camera**. Opening the list does not start recording.
2. Select the device under **Windows camera**. Use **Refresh** after plugging in a camera. Choose **Open camera** to preview. Choose **Start recording** when ready. A short pause is possible as Studio reopens the device for silent video. Preview time is excluded. Studio tries 1280 × 720 at 30 fps first, then the device default.
3. A manual recording has no live lap times and no track marks. Use [automatic practice timing](#automatic-practice-timing) to time while driving.
4. After at least two seconds, choose **Stop and save run**. Open the new Run for calibration, tracking and analysis. **Discard** removes the unsaved recording.

If the list is empty, check the cable and Windows camera privacy settings for desktop apps. Close other camera apps and refresh. If the camera disconnects during preview, wait for the new picture and check the framing. The preview reconnects automatically. Starting a recording starts a fresh clock. If the camera disconnects during a manual recording, save the available video before reconnecting. Saving requires at least two seconds of recording.

For a phone, choose **Connect a phone** and use the displayed RTMP settings on a trusted network. Keep the stream key private. Only this option opens a network receiver. A local Windows camera needs no phone or network connection.

## 1. Video

**Studio 0.4.13** · Drop a video on the Session list to start a dated Session with **Run 1**. For the next outing, drop another video on the open Session or choose **Add run from video**. To plan several outings, create a Session for the practice day and add a Run for each outing. Choose **Link video → Upload video → Add source**. Select **Open run** to continue with setup. You can create the Session before you film. Use **Guide** for a walkthrough.

![A landscape phone on a tripod covers the circuit](../frontend/src/guide/images/phone.webp)

Raise the tripod until a car stays visible behind the closest barrier. Leave room around the outside turns. Lock the viewpoint and record the same car crossing the near straight three times. Keep filming a little past the last crossing.

The illustrations show Studio 0.4.7. In Mac 0.4.8, select **Choose a race video** or drop a clip into Studio. From an open recording, choose **Sessions → Import video**. Studio accepts MP4, MOV, AVI, MKV and WebM files up to 512 MB.

**No clip yet?** Choose **See how to time your first lap** or [work through the race screenshots](Replay.md).

**Check your shot.** Can you see both sides of the straight and the seams at the far end? If a bridge hides the cars, plan to time them just beyond it.

## 2. Scale

![Automatic grid practice with the marked tile and the crossing target](lessons/Scale.png)

In the guide, drag the blue ring onto the amber cross. You can also select the ring with the keyboard and press Enter. Switch from **Camera** to **Overhead**. The same tile looks smaller in the distance in the camera view and square in the overhead view.

A new import starts **RCP Tile Detection** by itself, once. If **Track not recognized** appears, mark the track below or choose **Try again**. If **Check the track size** appears, count the tiles again and check that width and height are not exchanged. A saved calibration is never scanned again or replaced when you reopen the recording. Check that the outline covers every lane, because tracking ignores cars outside it. If **Part of the track is not covered** appears after tracking, choose **Extend track limits**, drag the outline over the missing lanes, save it and choose **Track again**. To revisit the map from analysis, open **Track setup**. Compare a nearby tile and a distant one against the grid. If a square covers two tiles, the speed scale will be wrong even if the grid lines look straight.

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

Open **Tracking** to return to car selection from analysis. In **Cars**, use **Find cars** to scan the starting frame. Choose **Follow this car** on the white and red cards. Name them **White** and **Red**. Leave the purple car out.

For a missed car, select **Add manually** and draw a tight box. Keep drawing to add another car. To replace a box, use the pencil on its card. When the button reads **Follow 2 cars**, press it.

**Check the selection.** Each name belongs to one car. Look for a frame where the cars separate if boxes overlap. Studio can follow up to six cars.

## 4. Finish

![The endpoints A and B span only the lane on the near straight](lessons/Finish.png)

With a map, select **Place the line** while Studio follows the cars. After tracking, choose **Finish line** in the analysis header. Without a map, Studio opens the camera view. Drag from the inside edge to the outside edge of one lane. Adjust A and B, then choose **Save finish line**.

The first pass starts the clock. The second pass in the same direction completes the lap. The third gives you another lap to compare. A line across two lanes can register unrelated passes. Move it and save again to recalculate without repeating detection.

## 5. Run analysis

![The hairpin lines up with a low point on the practice speed curve](lessons/Replay.png)

In the updated **Guide**, choose **Straight**, then **Hairpin**. Drag the white marker along the chart. The dot on the map follows it. The curve illustrates relative speed on a rendered track. It contains no measurements from the Hong Kong race.

In Studio 0.4.13, open **Run overview** to play the recording. Check the tracking boxes through the hairpin. With multiple cars, choose **All cars** to compare best laps, speed, distance and peak G. Watch **Current cars** as you drag the timeline. The dot moves outward in a turn, up under braking and down under acceleration.

1. Click a row under **Lap times** to inspect one lap. For a comparison, check several rows and choose **Compare laps**.
2. Set **Reference**. Select a sector and drag the chart to compare both cars at the same distance. Other selected laps remain visible on the map and chart.
3. Toggle **Acceleration** or **Lat G** above the chart. Compare when each driver gains speed on exit. Turn off **Follow zoom** to see traffic around the car.

![The two cameras in Lap Analysis show Green and Red at 16.9 m on different laps.](showcase/LapAnalysis.png)

**Seeing only the timeline?** Check for a saved scale, a finish line and two complete distance traces. Without a scale you can still time laps and replay video. [Check the requirements](Reference.md#read-the-gap).

Read the speed and gap together. A car may be quicker at the apex but lose time on the exit. If the gap grows from +0.050 s to +0.180 s through a turn, the selected car lost **0.130 s** in that section. Check the video before blaming the line. Traffic or a tracking error could explain the change.

## Keep your results

In Studio 0.4.13, press **Esc** and choose **Open report** on the Run to revisit its latest results. Use a new Run for the next outing. Export CSV or JSON before tracking again if you need a separate copy of the measurements.

From setup, choose **Back to runs**. To remove an outing or an entire Session, select the bin beside the edit button and confirm. Choose **Trash → Restore** to recover it. Recordings remain in the library.

In Mac 0.4.8, choose **Report → Save session**, enter a name such as **Hairpin practice · Run 1**, then save. Press **Esc** to return to **Sessions** and open **Saved sessions**. Check that your copy shows the same lap times. Use **Back to sessions** to leave the archive. Keep the original recording for playback.

## Hong Kong race example

Source footage by [M.A.R.A Auto](https://www.youtube.com/@maraauto). Watch the [2023 Kyosho Mini Z Cup in Hong Kong](https://www.youtube.com/watch?v=twyn-rsIvxg&t=26s) from **00:26.18 to 00:53.06** in the Wide Touring A Main. The repository contains no copy of this race video.

1. Use a local copy you have permission to analyze. For the original 1920 × 1080 recording at 60 fps, try **F1571** through **F3183**. If your copy begins elsewhere, locate the start visually. The separate test clip below has 1,614 frames after import and begins at **F0**.
2. On the starting grid, name the green car **Green** and the red car farther right **Red**. In the test clip their centers were near **(1281, 768)** and **(1813, 563)** in pixels from the upper left. Verify the paint before trusting the coordinates.
3. To reproduce the timing check, skip the floor scale. Enable **Find cars again after a gap** and **Double-check gaps** in **Settings**. Follow both cars, then choose **Finish line** in the analysis header. On the first frame, draw the line from approximately **(1020, 680)** to **(1275, 935)**. These positions apply only to the uncropped test view.
4. Around **00:34** in the source video, watch the green car alongside another car and the red car near a moving pole. Step through the encounter. A visible box can still be following the wrong car.

### Earlier timing exercise without a floor scale

The original Windows 0.4.3 test produced these rounded times on CPU and an RTX 5090. The [Windows 0.4.7 comparison](Replay.md#why-the-two-examples-give-different-gaps) uses a different finish line and a calibrated map. The times are examples. Different cuts, finish lines and selections can change them.

| Car | Lap 1 | Lap 2 | Best |
| --- | ---: | ---: | ---: |
| Green | 10.278 s | 11.621 s | 10.278 s |
| Red | 12.922 s (Est.) | 10.120 s | 10.120 s |

**Which lap won?** Red lap 2 was 0.158 s quicker than Green lap 1. Selecting Green as the lap to show gives a positive gap. Reverse the selection to reverse the sign.

**Why is Red lap 1 estimated?** A crossing fell between reliable observations. Try moving the gate to a visible section. Compare the new timing with the original export.

**Want to compare corners?** Add a floor scale and set the line on the map. Timing alone cannot supply speed, sectors or a distance chart. The [calibrated replay](Replay.md) uses another finish line on the same straight. Follow its charts to find where Green lost the lead and [compare the two timing setups](Replay.md#why-the-two-examples-give-different-gaps).

[Return to Studio](../README.MD) · [How measurements work](Reference.md)
