import assert from "node:assert/strict";
import { checkManualLimits, editorHeaders } from "./manualLimits.browser.mjs";

export function clearLimits(video) {
  video.calibration.limits_checked = false;
  video.calibration.drive_mask = null;
}

export async function untrackedEditor(route, unchecked = false) {
  const response = await route.fetch();
  const { video } = await response.json();
  if (unchecked) clearLimits(video);
  video.tracked = false;
  const headers = { ...response.headers(), "x-rc-tracks": "none" };
  delete headers["content-length"];
  await route.fulfill({ response, headers, json: { video, result: null } });
}

export async function uncheckedRecording(route) {
  const response = await route.fetch();
  const json = await response.json();
  clearLimits(json.video);
  await route.fulfill({ response, json });
}

export async function checkLimits({ page, opened, result, frame, openRun, button, writes, errors }) {
  // Delay the optional check until the driver has started changing the grid.
  await page.route("**/api/device", (route) => route.fulfill({
    json: { recommended: "cpu", cuda_available: false, rf_detr: true, reason: "fixture" },
  }), { times: 1 });
  await page.reload();
  const version = opened.headers()["x-rc-tracks"];
  assert.ok(version);
  const recording = opened.url().replace(/\/editor$/, "");
  await page.route(opened.url(), uncheckedRecording, { times: 2 });
  const delayed = Promise.withResolvers();
  const delivered = Promise.withResolvers();
  const check = recording + "/calibration/backfill-limits";
  const outline = { outer: [[0, 0], [6, 0], [6, 3], [0, 3]], holes: [] };
  await page.route(check, async (route) => {
    const cal = route.request().postDataJSON();
    await delayed.promise;
    await route.fulfill({
      headers: editorHeaders(route),
      json: { ...cal, limits_checked: true, drive_mask: outline },
    });
    delivered.resolve();
  }, { times: 2 });
  const attempt = page.waitForRequest(check, { timeout: 8000 });
  await openRun();
  await attempt;
  await button("Track setup", frame).click();
  await button("Adjust the grid").click();
  const tools = page.locator("fieldset.tools");
  await button("Clear corners", tools).click();
  const unsaved = tools.getByText("Unsaved", { exact: true });
  await unsaved.waitFor({ timeout: 3000 });
  const steps = page.locator("nav.stepper");
  await button("Cars", steps).click();
  assert.ok(await button("Add manually").isEnabled());
  assert.equal(await button("Find cars").count(), 0);
  assert.ok(await button("Follow 1 car").isDisabled());
  const draft = page.getByRole("status").filter({ hasText: "Save or reset your calibration" });
  await button("Adjust the grid", draft).click();
  await unsaved.waitFor({ timeout: 3000 });
  delayed.resolve();
  await delivered.promise;
  await page.evaluate(() => new Promise((resolve) =>
    requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
  ));
  assert.ok(await unsaved.isVisible(), "A late limits check discarded the edit");
  assert.match(await tools.innerText(), /Corners 0\/4 · Line 2\/2/);
  // Reset resumes delivery. Edit again while the derived telemetry is in flight.
  const reset = button("Reset", tools);
  const telemetry = recording + "/results";
  const release = Promise.withResolvers();
  await page.route(telemetry, async (route) => {
    await release.promise;
    await route.fulfill({ headers: { ...editorHeaders(route), "X-RC-Tracks": version }, json: result });
  }, { times: 1 });
  const refresh = page.waitForRequest(telemetry, { timeout: 5000 });
  await reset.click();
  await refresh;
  assert.match(await tools.innerText(), /Corners 4\/4 · Line 2\/2/);
  assert.ok(await reset.isDisabled());
  await button("Clear corners", tools).click();
  await unsaved.waitFor({ timeout: 3000 });
  release.resolve();
  const retry = page.waitForResponse(telemetry, { timeout: 5000 });
  await reset.click();
  await retry;
  await button("Track limits · On").waitFor({ timeout: 3000 });
  assert.ok(await reset.isDisabled());
  assert.deepEqual(writes, [["POST", new URL(check).pathname]]);
  assert.deepEqual(errors, []);
  console.log("A delayed track limits check preserves unsaved corners and Reset.");

  // Hold only the refresh after the editor opens.
  await page.reload();
  const stale = Promise.withResolvers();
  const refreshing = Promise.withResolvers();
  await page.route(telemetry, async (route) => {
    refreshing.resolve();
    await stale.promise;
    await route.fulfill({ headers: { ...editorHeaders(route), "X-RC-Tracks": version }, json: result });
  }, { times: 1 });
  await openRun();
  await button("Tracking", frame).click();
  await refreshing.promise;
  await page.locator(".cp-saved").getByTitle("Rename car", { exact: true }).click();
  await page.getByLabel("Car name", { exact: true }).fill("Copper");
  stale.resolve();
  const updated = page.waitForResponse(telemetry, { timeout: 5000 });
  await button("Save name").click();
  assert.equal((await (await updated).json()).cars[0].name, "Copper");
  await button("Track limits · On").waitFor({ timeout: 3000 });
  const car = page.locator(".cp-saved .repair strong");
  assert.equal(await car.innerText(), "Copper");
  assert.deepEqual(writes.slice(1), [
    ["POST", new URL(check).pathname],
    ["PATCH", new URL(recording).pathname + "/cars/" + result.cars[0].id],
  ]);
  assert.deepEqual(errors, []);
  console.log("Renaming a car during a limits refresh keeps the new name.");

  // Leave mid-check. The server finishes after the next open reads the old
  // calibration, but before that editor's POST. Only the metadata is stale.
  await page.reload();
  const departed = Promise.withResolvers();
  await page.route(check, async (route) => {
    await departed.promise;
    await route.fulfill({ headers: editorHeaders(route), json: null });
  }, { times: 1 });
  const reads = [];
  const watch = (request) => {
    if ([opened.url(), recording].includes(request.url())) reads.push(request.url());
  };
  page.on("request", watch);
  // Keep interception active until both overlapping routes have finished.
  await page.route(opened.url(), uncheckedRecording);
  const startCheck = page.waitForRequest(check, { timeout: 5000 });
  await openRun();
  await startCheck;
  await button("Back to runs", frame).click();
  const current = await page.request.get(recording);
  const saved = await page.request.put(recording + "/calibration", {
    headers: { "x-rc-setup": current.headers()["x-rc-setup"] },
    data: { ...result.calibration, drive_mask: outline },
  });
  assert.ok(saved.ok());
  const skipped = page.waitForResponse(check, { timeout: 5000 });
  const reopening = page.waitForRequest(opened.url());
  await openRun();
  await reopening;
  departed.resolve();
  assert.equal(await (await skipped).json(), null);
  await button("Tracking", frame).click();
  await button("Track limits · On").waitFor({ timeout: 5000 });
  await page.unroute(opened.url(), uncheckedRecording);
  page.off("request", watch);
  assert.deepEqual(reads, [opened.url(), opened.url(), recording], "Read the current calibration once after a skipped check");
  assert.equal(await car.innerText(), "Copper");
  assert.deepEqual(writes.slice(3), Array(2).fill(["POST", new URL(check).pathname]));
  assert.deepEqual(errors, []);
  console.log("Reopening a Run picks up limits committed between metadata and backfill.");

  await checkReportRetry({ page, recording, telemetry, openRun, button, frame, writes });
  await checkManualLimits({ page, button, recording, writes, car });
  await checkFinishRetry({ page, button, recording, telemetry, writes, frame });
  assert.deepEqual(errors, []);
}

async function checkReportRetry({ page, recording, telemetry, openRun, button, frame, writes }) {
  // The outline was saved, but the first refresh returns an unreadable report.
  await page.reload();
  const editor = recording + "/editor";
  await page.route(editor, uncheckedRecording, { times: 1 });
  const release = Promise.withResolvers();
  const reads = [];
  const watch = (request) => {
    if ([editor, telemetry].includes(request.url())) reads.push(request.url());
  };
  page.on("request", watch);
  await page.route(telemetry, async (route) => {
    if (reads.length === 2) return route.fulfill({ headers: editorHeaders(route), contentType: "application/json", body: "{" });
    await release.promise;
    await route.continue();
  }, { times: 2 });
  const before = writes.length;
  const viewport = page.viewportSize();
  await page.setViewportSize({ width: 360, height: 740 });
  await openRun();
  const alert = page.getByRole("alert").filter({ has: button("Refresh report") });
  await alert.waitFor({ timeout: 5000 });
  assert.equal(await page.locator("[data-analysis-desk]").count(), 0);
  assert.match(await alert.innerText(), /Changes saved\. The report could not be refreshed\./);
  await button("Back to runs", alert).waitFor();
  await button("Quick guide").click();
  await button("Close guide").click();
  await button("Quick guide").and(page.locator(":focus")).waitFor({ timeout: 3000 });
  await page.locator(".mast .tour-link").last().click();
  await button("Done", page.getByRole("dialog")).click();
  await button("简体中文").click();
  const retry = button("刷新报告");
  await retry.waitFor({ timeout: 3000 });
  await button("返回出车记录").waitFor({ timeout: 3000 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  await retry.click();
  await page.locator(".mast .tour-link").last().click();
  const settings = page.getByRole("dialog");
  await settings.waitFor();
  release.resolve();
  await retry.waitFor({ state: "hidden", timeout: 5000 });
  assert.ok(await settings.isVisible());
  await page.keyboard.press("Escape");
  await page.setViewportSize(viewport);
  await button("English", frame).click();
  await button("Tracking", frame).click();
  await button("Track limits · On").waitFor({ timeout: 3000 });
  page.off("request", watch);
  assert.deepEqual(reads, [editor, telemetry, telemetry]);
  assert.deepEqual(writes.slice(before), [["POST", new URL(recording).pathname + "/calibration/backfill-limits"]]);
  console.log("A failed automatic refresh can retry without replaying a save.");
}

async function checkFinishRetry({ page, button, recording, telemetry, writes, frame }) {
  const before = writes.length;
  await button("Analysis report").click();
  await button("Finish line", frame).click();
  await button("Clear line", page.getByRole("dialog")).click();
  await page.route(telemetry, (route) => route.fulfill({
    headers: editorHeaders(route), contentType: "application/json", body: "{",
  }), { times: 1 });
  await button("Use automatic line").click();
  const refresh = button("Refresh report");
  await refresh.waitFor({ timeout: 5000 });
  assert.equal(await page.locator("dialog[open]").count(), 0);
  const recovered = page.waitForResponse(telemetry, { timeout: 5000 });
  await refresh.click();
  const report = await (await recovered).json();
  assert.deepEqual(report.calibration.finish, []);
  // The setup has no line now, so the report times the laps from the default line.
  assert.equal(report.finish.default, true);
  assert.equal(report.cars[0].laps.length, 1);
  assert.deepEqual(writes.slice(before), [["PUT", new URL(recording).pathname + "/calibration/finish"]]);
  await button("Back to runs", frame).waitFor({ timeout: 5000 });
  await button("Place the line", frame).waitFor({ timeout: 5000 });
  await frame.locator('.metricLaps [data-lap$="/7/1"]').waitFor({ timeout: 5000 });
  assert.equal(await frame.getByText("No complete laps", { exact: true }).count(), 0);
  console.log("Finish-line retry opens the refreshed report without a second save.");
  await checkFinishReturn({ page, frame, button, writes, recording, telemetry });
}

async function checkFinishReturn({ page, frame, button, writes, recording, telemetry }) {
  const before = writes.length;
  const place = button("Place the line", frame);
  const slider = frame.locator("#slider");
  await slider.fill("51");
  await place.press("Enter");
  await button("Camera view").waitFor();
  assert.ok(await frame.evaluate((host) => host.inert));
  await page.keyboard.press("ArrowRight");
  assert.equal(await slider.inputValue(), "51");
  await page.keyboard.press("Escape");
  await page.waitForFunction(
    (trigger) => trigger.getRootNode().activeElement === trigger,
    await place.elementHandle(),
    { timeout: 3000 },
  );
  assert.equal(await slider.inputValue(), "51");
  assert.ok(await frame.evaluate((el) => !el.inert && el === document.activeElement));
  await page.keyboard.press("Enter");
  await button("Camera view").click();
  await page.locator("nav.stepper [aria-current=step]:focus").waitFor({ timeout: 3000 });
  await button("Set on overhead map").waitFor();
  assert.equal(await page.getByRole("slider", { name: "Playback position" }).inputValue(), "51");
  await button("Analysis report").click();

  await button("Tracking", frame).click();
  await button("Track").click();
  await button("Looks right, choose cars").click();
  await button("Analysis report").click();
  await button("Track setup", frame).first().click();
  await button("Looks right, back to Run analysis").click();
  await place.waitFor();
  assert.deepEqual(writes.slice(before), []);

  // A committed line replaces the mounted report even when its limits are unchanged.
  await button("Back to runs", frame).click();
  await page.route(recording + "/editor", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    delete json.result.bird;
    await route.fulfill({ response, json });
  }, { times: 1 });
  await page.locator(".actRun .actOpen").first().click();
  const release = Promise.withResolvers();
  const overhead = recording + "/overhead";
  await page.route(overhead, async (route) => {
    await release.promise;
    await route.continue();
  }, { times: 1 });
  const pending = page.waitForRequest(overhead, { timeout: 5000 });
  await place.click();
  await pending;
  try {
    await page.locator("[data-analysis-desk][inert]").waitFor({ timeout: 3000 });
  } finally {
    release.resolve();
  }
  const plane = page.locator(".of-modal .cal-plane");
  await plane.locator("img").evaluate((img) => img.decode());
  const { width, height } = await plane.boundingBox();
  for (const y of [0.2, 0.4])
    await plane.click({ position: { x: width / 2, y: height * y } });
  const read = page.waitForResponse(telemetry, { timeout: 5000 });
  await button("Save finish line").click();
  assert.equal((await (await read).json()).calibration.finish.length, 2);
  await button("Back to runs", frame).waitFor({ timeout: 5000 });
  await place.waitFor({ state: "hidden", timeout: 5000 });
  assert.deepEqual(writes.slice(before), [["PUT", new URL(recording).pathname + "/calibration/finish"]]);
  console.log("Finish cancellation preserved the frame and focus. Saving replaced the report once.");
}
