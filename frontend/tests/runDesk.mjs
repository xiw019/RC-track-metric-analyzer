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
  async function openRun() {
    await page.locator(".actRun .actOpen").first().click();
  }
  await page.goto(origin);
  await openRun();
  const result = await (await results).json();
  const stats = await checkDesk(page);
  checkTelemetry(stats, result);
  assert.deepEqual(writes, []);
  assert.deepEqual(errors, []);

  const frame = page.frameLocator("iframe").first();
  await frame.getByRole("button", { name: "Run data", exact: true }).click();
  const shared = page.locator(".replayInsights");
  await shared.getByText("Lap Analysis", { exact: true }).click();
  await shared.locator(".runLaps section button").first().click();
  await shared.locator(".runPath path").waitFor();
  await shared.getByText("Back to replay").click();
  assert.equal(await frame.locator(".overviewTables input:checked").count(), 2);
  await frame.locator("#primary button").last().click();
  assert.equal(await frame.locator("#slider").inputValue(), "200");
  await frame.locator("#primary button").first().click();
  const atFrame = Math.round(
    (result.cars[0].laps[0].start_time + 1) * result.video.fps,
  );
  await frame.locator("#slider").fill(String(atFrame));
  await frame.locator("#jump0").click();
  assert.match(await frame.locator("#elapsed").textContent(), /^1\.0/);
  await frame.locator("#primary button").first().click();
  await frame.locator("#lap0_0 td").nth(2).click();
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
  const desk = await page.locator("iframe").elementHandle();
  const player = await desk.contentFrame();
  await player.waitForFunction(
    () => Number(document.getElementById("slider").value) > 50,
    null,
    { timeout: 5000 },
  );
  await frame.locator("#play").click();
  await player.waitForFunction(() =>
    [...document.querySelectorAll("video")].every(
      (v) => v.readyState >= 2 && !v.seeking,
    ),
  );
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
  await frame.locator("#lap0_0").waitFor();
  await frame.getByRole("button", { name: "English", exact: true }).waitFor();
  assert.equal(await page.locator("iframe").count(), 1);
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
    "**/api/videos/*/results",
    async (route) => {
      const response = await route.fetch();
      const json = await response.json();
      json.cars[0].samples[atFrame].observed = false;
      await route.fulfill({ response, json });
    },
    { times: 1 },
  );
  await openRun();
  await button("Tracking", frame).click();
  await button("Stop following " + result.cars[0].name).click();
  const empty = button("Pick a car to follow");
  await empty.waitFor();
  await button("Analysis report").click();
  await button("All tools", frame).click();
  await button("Frame data").click();
  await page.getByText("Gap at F" + gap.frame, { exact: true }).waitFor();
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
  assert.ok(await reselect.isVisible());
  assert.ok(await button("Back to telemetry").isVisible());
  assert.ok(await empty.isHidden());
  await answerReselect(true);
  await empty.waitFor();
  assert.ok(await reselect.isHidden());
  const original = await page.request.get((await results).url());
  assert.deepEqual((await original.json()).cars[0].samples[atFrame], gap);
  assert.deepEqual(writes, []);
  assert.deepEqual(errors, []);
  console.log("Reselecting after removing the last car requires confirmation.");

  // Delay the optional check until the driver has started changing the grid.
  await page.reload();
  const recording = (await results).url().replace(/\/results$/, "");
  await page.route(recording, async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    json.calibration.limits_checked = false;
    json.calibration.drive_mask = null;
    await route.fulfill({ response, json });
  }, { times: 2 });
  const delayed = Promise.withResolvers();
  const delivered = Promise.withResolvers();
  const check = recording + "/calibration/backfill-limits";
  const outline = { outer: [[0, 0], [6, 0], [6, 3], [0, 3]], holes: [] };
  await page.route(check, async (route) => {
    const cal = route.request().postDataJSON();
    await delayed.promise;
    await route.fulfill({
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
    await route.fulfill({ json: result });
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

  // The initial results request comes first. Hold only the limits refresh.
  await page.reload();
  const stale = Promise.withResolvers();
  const refreshing = Promise.withResolvers();
  let reads = 0;
  await page.route(telemetry, async (route) => {
    if (++reads === 1) return route.continue();
    refreshing.resolve();
    await stale.promise;
    await route.fulfill({ json: result });
  }, { times: 2 });
  await openRun();
  await button("All tools", frame).click();
  await refreshing.promise;
  await button("Rename car").click();
  await page.getByLabel("Car name", { exact: true }).fill("Copper");
  stale.resolve();
  const updated = page.waitForResponse(telemetry, { timeout: 5000 });
  await button("Save name").click();
  assert.equal((await (await updated).json()).cars[0].name, "Copper");
  await button("Track limits · On").waitFor({ timeout: 3000 });
  const car = page.getByLabel("Select car for telemetry");
  assert.equal(await car.locator("option:checked").innerText(), "Copper");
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
    await route.fulfill({ json: null });
  }, { times: 1 });
  let opens = 0;
  await page.route(recording, async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    if (++opens <= 2) {
      if (opens === 2) {
        const saved = await page.request.put(recording + "/calibration", {
          data: { ...json.calibration, drive_mask: outline },
        });
        assert.ok(saved.ok());
        departed.resolve();
      }
      json.calibration.limits_checked = false;
      json.calibration.drive_mask = null;
    }
    await route.fulfill({ response, json });
  });
  const startCheck = page.waitForRequest(check, { timeout: 5000 });
  await openRun();
  await startCheck;
  await button("Back to runs", frame).click();
  const skipped = page.waitForResponse(check, { timeout: 5000 });
  await openRun();
  assert.equal(await (await skipped).json(), null);
  await button("All tools", frame).click();
  await button("Track limits · On").waitFor({ timeout: 5000 });
  assert.equal(opens, 3, "Read the current calibration once after a skipped check");
  assert.equal(await car.locator("option:checked").innerText(), "Copper");
  assert.deepEqual(writes.slice(3), Array(2).fill(["POST", new URL(check).pathname]));
  assert.deepEqual(errors, []);
  console.log("Reopening a Run picks up limits committed between metadata and backfill.");
} finally {
  await browser.close();
}
