import assert from "node:assert/strict";
import { chromium } from "playwright-core";
import { checkDesk } from "./desk.browser.mjs";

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
  const results = page.waitForResponse((r) => r.url().endsWith("/results"));
  async function openRecording() {
    await page.locator(".actMedia").click();
    await page.locator(".recording-row button").first().click();
  }
  await page.goto(origin);
  await openRecording();
  const result = await (await results).json();
  const stats = await checkDesk(page);
  checkTelemetry(stats, result);
  assert.deepEqual(writes, []);
  assert.deepEqual(errors, []);

  const frame = page.frameLocator("iframe").first();
  await frame.locator("#primary button").nth(2).click();
  const slider = frame.locator("#slider");
  await slider.fill("50");
  await frame.locator("#play").click();
  const desk = await page.locator("iframe").elementHandle();
  const player = await desk.contentFrame();
  await player.waitForFunction(
    () => Number(document.getElementById("slider").value) > 50,
    null,
    { timeout: 5000 },
  );
  await frame.locator("#play").click();
  await frame.locator("#primary button").nth(1).click();
  await frame.getByRole("button", { name: "Save report", exact: true }).click();
  await page.locator("#sessionName").fill("Oval review");
  await page.locator(".shelf form button").click();
  await page.locator(".shelfItem").filter({ hasText: "Oval review" }).click();
  const archive = page.frameLocator("dialog iframe");
  await archive.locator("#lap00").waitFor();
  await archive.getByRole("button", { name: "Back to reports" }).click();
  await page.locator(".shelfHead button").first().click();
  await frame.locator("[data-language]").click();
  await frame.getByRole("button", { name: "English", exact: true }).waitFor();
  await page.reload();
  await openRecording();
  await frame.locator("#lap00").waitFor();
  await frame.getByRole("button", { name: "English", exact: true }).waitFor();
  assert.equal(await page.locator("iframe").count(), 1);
  assert.deepEqual(writes, [
    ["POST", `/api/videos/${result.video.id}/sessions`],
  ]);
  assert.deepEqual(errors, []);
  console.log(
    "Browser checks passed for two laps, four viewports and 2412 telemetry values.",
  );
} finally {
  await browser.close();
}
