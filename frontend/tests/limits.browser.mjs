import assert from "node:assert/strict";
import { checkManualLimits, editorHeaders } from "./manualLimits.browser.mjs";

export async function untrackedEditor(route) {
  const response = await route.fetch();
  const { video } = await response.json();
  video.tracked = false;
  const headers = { ...response.headers(), "x-rc-tracks": "none" };
  delete headers["content-length"];
  await route.fulfill({ response, headers, json: { video, result: null } });
}

export async function checkLimits({ page, opened, result, frame, openRun, button, writes, errors }) {
  const recording = opened.url().replace(/\/editor$/, "");
  const current = await page.request.get(recording);
  const saved = await page.request.put(recording + "/calibration", {
    headers: { "x-rc-setup": current.headers()["x-rc-setup"] },
    data: { ...result.calibration, drive_mask: { outer: [[0, 0], [6, 0], [6, 3], [0, 3]], holes: [] } },
  });
  assert.ok(saved.ok());
  await page.reload();
  const telemetry = recording + "/results";
  await openRun();
  await button("Tracking", frame).click();
  await page.locator(".cp-saved").getByTitle("Rename car", { exact: true }).click();
  await page.getByLabel("Car name", { exact: true }).fill("Copper");
  await button("Save name").click();
  const car = page.locator(".cp-saved .repair strong");
  await car.getByText("Copper", { exact: true }).waitFor({ timeout: 5000 });
  assert.deepEqual(writes, [["PATCH", new URL(recording).pathname + "/cars/" + result.cars[0].id]]);
  await checkManualLimits({ page, button, recording, writes, car });
  await checkFinishRetry({ page, button, recording, telemetry, writes, frame });
  assert.deepEqual(errors, []);
}

// The save succeeded, but the refresh returned an unreadable report.
async function checkRefreshNotice(page, button) {
  const viewport = page.viewportSize();
  await page.setViewportSize({ width: 720, height: 740 });
  const alert = page.getByRole("alert").filter({ has: button("Refresh report") });
  await alert.waitFor({ timeout: 5000 });
  assert.equal(await page.locator("[data-analysis-desk]").count(), 0);
  assert.match(await alert.innerText(), /Changes saved\. The report could not be refreshed\./);
  await button("Back to runs", alert).waitFor();
  await button("Quick guide").click();
  await button("Close guide").click();
  await button("Quick guide").and(page.locator(":focus")).waitFor({ timeout: 3000 });
  await button("简体中文").click();
  await button("刷新报告").waitFor({ timeout: 3000 });
  await button("返回出车记录").waitFor({ timeout: 3000 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  await button("English").click();
  await page.setViewportSize(viewport);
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
  await checkRefreshNotice(page, button);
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
