import { checkPreviewRelease } from "./previewRelease.browser.mjs";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { chromium } from "playwright-core";
import { checkGridPreview } from "./gridPreview.browser.mjs";
import { checkLimits } from "./limits.browser.mjs";
import { checkDialogSaves, checkSetupRead, checkSetupDuringJob, checkJobBoundary } from "./setupRead.browser.mjs";
import { checkSetupConflict } from "./setupConflict.browser.mjs";
import { checkReportConflict, checkRefreshConflict } from "./reportConflict.browser.mjs";
import { checkCarEdits, checkJobReset } from "./carEdits.browser.mjs";
import { checkDriverMessages, checkGapScan, checkPartialTrack } from "./driverMessages.browser.mjs";
import { checkFeedback } from "./feedback.browser.mjs";
import { checkSparseReplay } from "./sparseReplay.browser.mjs";
import { checkCorrection, checkReviewReadiness } from "./correction.browser.mjs";
import { checkSelectionScan, checkFirstScan } from "./selectionScan.browser.mjs";
import { checkDesk, deskLap } from "./desk.browser.mjs";
import { checkSavedReport } from "./savedReport.browser.mjs";
import { checkLibraryReuse, checkRunReturn } from "./runReturn.browser.mjs";
import { checkStartup, checkStartupReload } from "./startup.browser.mjs";
import { checkActivityIndex } from "./activityIndex.browser.mjs";
import { checkTrackingReconnect } from "./trackingReconnect.browser.mjs";

// Compare the rendered text against the API, independently of the display helpers.
function checkTelemetry(stats, result) {
  const [car] = result.cars;
  assert.equal(car.laps.length, 2);
  const [first, second] = car.laps;
  assert.ok(Math.abs(first.lap_time - 8) < 0.01);
  assert.ok(Math.abs(second.lap_time - 8.75) < 0.01);
  const { laps } = result.chrono.cars[car.id];
  const distance = result.chrono.length;
  assert.deepEqual(
    stats.map((s) => s.unit),
    ["mph", "km/h"],
  );
  for (const { unit, trace } of stats) {
    assert.equal(trace.length, 201);
    for (let i = 0; i <= 200; i++) {
      const elapsed = i === 200 ? first.lap_time : laps[1].time[i];
      const other = i === 200 ? second.lap_time : laps[2].time[i];
      const gap = elapsed - other;
      const frame = Math.round((first.start_time + elapsed) * result.video.fps);
      const row = car.samples[frame];
      const speed = laps[1].speed[i] / (unit === "mph" ? 1.609344 : 1);
      const metres = ((i * distance) / 200).toFixed(1);
      const sector = i < 67 ? 1 : i < 134 ? 2 : 3;
      assert.deepEqual(
        trace[i],
        [
          speed.toFixed(1),
          metres,
          (gap < 0 ? "−" : "+") + Math.abs(gap).toFixed(3),
          row.g_lat.toFixed(2),
          row.g_long.toFixed(2),
          `S${sector}　 ${metres} / ${distance.toFixed(1)} m`,
        ],
        `${unit} at position ${i}`,
      );
    }
  }
}

const origin = process.argv[2];
assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);

async function checkJobRecovery(page) {
  const [session] = await (await page.request.get(origin + "/api/activities")).json();
  const [run] = session.runs;
  const [link] = run.sources;
  const job = { id: "active", session_id: session.id, run_id: session.runs[0].id, video_id: link.id, status: "running", progress: 0 };
  await page.route("**/api/jobs", (r) => r.fulfill({
    json: [{ ...job, id: "old", video_id: link.asset_id }, job],
  }));
  await page.route("**/api/jobs/active", (r) => r.fulfill({ json: job }));
  const view = origin + "/api/videos/" + link.id;
  const editor = view + "/editor";
  const opened = [];
  page.on("request", (req) => {
    if (/^\/api\/videos\/[^/]+(\/(results|editor))?$/.test(new URL(req.url()).pathname))
      opened.push(req.url());
  });
  for (const [part, message] of [
    ["metadata", "Run source unavailable."],
    ["report", "The saved report does not match this Run source."],
  ]) {
    await page.route(editor, async (route) => {
      const response = await route.fetch();
      const json = await response.json();
      const video = part === "metadata" ? json.video : json.result.video;
      video.id = link.asset_id;
      await route.fulfill({ response, json });
    }, { times: 1 });
    await page.goto(origin);
    await page.getByText(message, { exact: true }).waitFor();
    assert.equal(await page.locator(".editorName").count(), 0);
    assert.deepEqual(opened.splice(0), [editor]);
  }
  const resumed = page.waitForRequest("**/api/jobs/active");
  const read = page.waitForResponse(editor);
  await page.reload();
  await resumed;
  assert.deepEqual(opened, [editor]);
  const response = await read;
  for (const [key, value] of [["session", session.id], ["run", run.id], ["source", link.id]]) {
    assert.equal(response.request().headers()["x-rc-" + key], value);
    assert.equal(response.headers()["x-rc-" + key], value);
  }
  for (const name of ["x-rc-setup", "x-rc-tracks"]) {
    assert.ok(response.headers()[name]);
    assert.notEqual(response.headers()[name], "none");
  }
  assert.equal(await page.locator(".editorName").innerText(), session.name + " / " + run.name);
}

const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage();
  const errors = [];
  const writes = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (path.startsWith("/api/") && request.method() !== "GET")
      writes.push([request.method(), path]);
  });
  const editor = page.waitForResponse("**/api/videos/*/editor");
  async function openRun() {
    await page.locator(".actRun .actOpen").first().click();
  }
  await page.goto(origin);
  await openRun();
  const opened = await editor;
  const { video, result } = await opened.json();
  assert.equal(result.video.id, video.id);
  assert.equal(opened.url(), origin + "/api/videos/" + video.id + "/editor");
  const stats = await checkDesk(page);
  checkTelemetry(stats, result);
  assert.deepEqual(writes, []);
  assert.deepEqual(errors, []);

  const frame = page.locator("[data-analysis-desk]");
  // One Export control saves the lap table, the frame rows and the full analysis.
  const exported = [];
  for (const name of ["Lap times CSV", "Frame data CSV", "Full analysis JSON"]) {
    await frame.getByText("Export", { exact: true }).click();
    const download = page.waitForEvent("download");
    await frame.getByRole("button", { name, exact: true }).click();
    const file = await download;
    const text = readFileSync(await file.path(), "utf8");
    exported.push(file.suggestedFilename());
    if (name === "Full analysis JSON") assert.equal(JSON.parse(text).cars[0].laps.length, 2);
    else assert.ok(text.trim().split("\n").length > 2, name + " is empty");
    assert.equal(await frame.locator("#tools details[open]").count(), 0);
  }
  assert.deepEqual(exported, ["laps.csv", "trajectory.csv", "session.json"]);
  await frame.getByRole("button", { name: "Run data", exact: true }).click();
  const shared = page.locator(".replayInsights");
  await shared.getByText("Lap Analysis", { exact: true }).click();
  await shared.locator(".runLaps section button").first().click();
  await shared.locator(".runPath path").waitFor();
  await shared.getByText("Back to replay").click();
  assert.equal(await frame.locator(".metricLaps input:checked").count(), 2);
  await frame.locator("#primary button").last().click();
  assert.equal(await frame.locator("#slider").inputValue(), "200");
  await frame.locator("#primary button").first().click();
  const atFrame = Math.round(
    (result.cars[0].laps[0].start_time + 1) * result.video.fps,
  );
  await frame.locator("#slider").fill(String(atFrame));
  // The desk and Run data show the values of one server read.
  async function checkMetrics() {
    const panel = frame.locator(".trackMetrics");
    const [session] = await (await page.request.get(origin + "/api/activities")).json();
    const read = await page.request.get(origin
      + `/api/activities/${session.id}/runs/${session.runs[0].id}/metrics?source=${result.video.id}`);
    const { vehicles: [car] } = await read.json();
    const row = panel.locator(".runSummary tbody tr");
    const cells = await row.locator("td").allInnerTexts();
    assert.equal(cells[4], car.average.toFixed(3));
    assert.equal(cells[10], car.peak_g.toFixed(2));
    const at = Number(await frame.locator("#slider").inputValue());
    const sample = result.cars[0].samples[at];
    const elapsed = at / result.video.fps - result.cars[0].laps[0].start_time;
    const now = await panel.locator(".metricNow tbody td").allInnerTexts();
    assert.deepEqual(now.slice(1), ["1", elapsed.toFixed(3), sample.speed.toFixed(1), ...[sample.accel, sample.g_long, sample.g_lat,
      sample.g_total].map((value) => value.toFixed(2))]);
    await frame.getByRole("button", { name: "Run data", exact: true }).click();
    const shared = page.locator(".replayInsights .runSummary tbody tr");
    await shared.waitFor();
    assert.deepEqual(await shared.locator("td").allInnerTexts(), cells);
    await page.locator(".replayInsights").getByText("Back to replay").click();
  }
  const rereads = [];
  const watchReport = (request) => {
    if (/\/(results|editor)$/.test(request.url())) rereads.push(request.url());
  };
  page.on("request", watchReport);
  await frame.getByRole("button", { name: "Tracking", exact: true }).click();
  await page.getByRole("button", { name: "Analysis report", exact: true }).click();
  await frame.locator(deskLap(1)).waitFor();
  page.off("request", watchReport);
  assert.deepEqual(rereads, []);
  assert.equal(await frame.locator("#slider").inputValue(), String(atFrame));
  assert.equal(await frame.locator(".metricLaps input:checked").count(), 2);
  await checkMetrics();
  // Without a selection, Lap Analysis opens the lap at the playhead at the same moment.
  await frame.getByRole("button", { name: "Clear", exact: true }).click();
  await frame.locator("#primary button").last().click();
  assert.match(await frame.locator("#elapsed").textContent(), /^1\.0/);
  await frame.locator("#primary button").first().click();
  await frame.locator(deskLap(2) + " button").press("Enter");
  await frame.locator("#focusA").waitFor();
  assert.match(await frame.locator("#focusA + .tag").textContent(), /L2/);
  await frame.locator("#primary button").first().click();
  await frame.locator(deskLap(1) + " button").click();
  await frame.locator("#focusA").waitFor();
  assert.equal(await frame.locator("#focusB").count(), 0);
  await frame.locator(".rowpick input").nth(1).check();
  await frame.locator("#focusB").waitFor();
  await frame.locator("#part2").click();
  assert.match(await frame.locator("#where").textContent(), /^S3/);
  await frame.locator("select[aria-label='Reference lap']").selectOption("0");
  assert.match(await frame.locator("#focusB + .tag").textContent(), /L1/);
  await frame
    .getByRole("button", { name: "Distance sync", exact: true })
    .click();
  await frame.getByRole("button", { name: "Time sync", exact: true }).click();
  const slider = frame.locator("#slider");
  await slider.fill("50");
  await frame.locator("#play").click();
  const desk = await frame.elementHandle();
  await page.waitForFunction(
    (host) => Number(host.shadowRoot.getElementById("slider").value) > 50,
    desk,
    { timeout: 5000 },
  );
  await frame.locator("#play").click();
  await page.waitForFunction((host) => {
    const videos = [...host.shadowRoot.querySelectorAll("video[src]")];
    return videos.length === 2 && videos.every((v) => v.readyState >= 2 && !v.seeking);
  }, desk);
  await desk.dispose();
  await frame.locator("#primary button").first().click();
  assert.equal(await frame.locator("video[src]").count(), 1);
  assert.equal(
    await frame.getByRole("button", { name: "Save report" }).count(),
    0,
  );
  assert.equal(
    await frame.locator("#ctx > select option:checked").innerText(),
    "Oval practice / Run 1",
  );
  await frame.locator("[data-language]").click();
  await frame.getByRole("button", { name: "English", exact: true }).waitFor();
  await page.reload();
  await openRun();
  await frame.locator(deskLap(1)).waitFor();
  await frame.getByRole("button", { name: "English", exact: true }).waitFor();
  assert.equal(await page.locator("[data-analysis-desk]").count(), 1);
  // A mapped Run raises no track alert.
  assert.equal(await page.getByRole("alert").count(), 0);
  assert.deepEqual(writes, []);
  assert.deepEqual(errors, []);
  console.log(
    "Browser checks passed for two laps, four viewports and 2412 telemetry values.",
  );

  // Introduce a gap in a single browser response after checking the original telemetry.
  const button = (name, scope = page) =>
    scope.getByRole("button", { name, exact: true });
  await button("English", frame).click();
  await button("Back to runs", frame).click();
  const gap = result.cars[0].samples[atFrame];
  assert.equal(gap.observed, true);
  await page.route(
    opened.url(),
    async (route) => {
      const response = await route.fetch();
      const json = await response.json();
      json.result.cars[0].samples[atFrame].observed = false;
      await route.fulfill({ response, json });
    },
    { times: 1 },
  );
  await openRun();
  await button("Tracking", frame).click();
  await button("Stop following " + result.cars[0].name).click();
  const empty = button("Pick a car to follow");
  await empty.waitFor();
  await button("Next gap").click();
  await page.getByText("Gap at F" + gap.frame, { exact: true }).waitFor();
  const range = () => page.locator(".cp-actions .cta").getAttribute("title");
  const whole = await range();
  const reselect = button("Reselect car");
  async function answerReselect(accept) {
    const answer = page.waitForEvent("dialog", { timeout: 5000 }).then(async (dialog) => {
      if (accept) await dialog.accept();
      else await dialog.dismiss();
      assert.equal(dialog.type(), "confirm");
      assert.match(dialog.message(), /^Discard pending selections/);
    });
    await Promise.all([answer, reselect.click()]);
  }
  await answerReselect(false);
  assert.equal(await range(), whole);
  await answerReselect(true);
  await empty.waitFor();
  assert.notEqual(await range(), whole);
  assert.match(await range(), new RegExp("^F" + gap.frame + " to F"));
  const original = await page.request.get(opened.url().replace(/editor$/, "results"));
  assert.deepEqual((await original.json()).cars[0].samples[atFrame], gap);
  assert.deepEqual(writes, []);
  assert.deepEqual(errors, []);
  console.log("Reselecting after removing the last car requires confirmation.");

  async function checkFresh(check) {
    const fresh = await browser.newPage();
    fresh.setDefaultTimeout(8500);
    fresh.on("pageerror", (error) => errors.push(error.message));
    await check(fresh, origin);
    await fresh.close();
  }
  await checkFresh(checkActivityIndex);
  await checkFresh(checkPreviewRelease);
  await checkFresh(checkSavedReport);
  await checkFresh(checkGridPreview);
  await checkFresh(checkDialogSaves);
  await checkFresh(checkTrackingReconnect);
  await checkLimits({ page, opened, result, frame, openRun, button, writes, errors });
  for (const check of [checkSetupRead, checkSetupDuringJob, checkJobBoundary, checkSetupConflict, checkReportConflict, checkRefreshConflict, checkCarEdits, checkJobReset, checkCorrection, checkReviewReadiness, checkSparseReplay, checkFeedback, checkDriverMessages, checkGapScan, checkPartialTrack, checkSelectionScan, checkFirstScan, checkJobRecovery, checkStartup, checkStartupReload, checkRunReturn, checkLibraryReuse]) {
    await checkFresh(check);
  }
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
