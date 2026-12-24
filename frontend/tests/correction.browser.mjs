import assert from "node:assert/strict";

import { clearLimits } from "./limits.browser.mjs";
import { editorHeaders } from "./manualLimits.browser.mjs";

export async function checkReviewReadiness(page, origin) {
  const button = (name, scope = page) => scope.getByRole("button", { name, exact: true });
  const launches = [];
  page.on("request", (request) => {
    if (/\/(find|track|recover)$/.test(new URL(request.url()).pathname)) launches.push(request.url());
  });
  await page.route("**/api/videos/*/{editor,results}", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    const opening = response.url().endsWith("/editor");
    if (opening) clearLimits(json.video);
    const result = opening ? json.result : json;
    result.cars[0].samples.find((sample) => sample.frame === 20).observed = false;
    await route.fulfill({ response, json });
  });
  for (const outcome of ["success", "failure"]) {
    const pending = Promise.withResolvers();
    await page.route("**/api/videos/*/calibration/backfill-limits", (route) => pending.resolve(route), { times: 1 });
    await page.goto(origin);
    await page.locator(".actRun .actOpen").first().click();
    const report = page.locator("[data-analysis-desk]");
    await report.locator("#slider").fill("20");
    await button("All tools", report).click();
    await button("Frame data").click();
    const held = await pending.promise;
    const status = page.getByText("Checking track limits. You can still select cars manually.", { exact: true });
    await status.waitFor();
    const retry = button("Track again"), gaps = button("Scan gaps");
    assert.ok(await retry.isDisabled());
    assert.ok(await gaps.isDisabled());
    assert.ok(await button("Reselect car").isEnabled());
    if (outcome === "success") {
      const metadata = held.request().url().replace(/\/calibration\/backfill-limits$/, "");
      const saved = await page.request.put(metadata + "/calibration", {
        headers: editorHeaders(held), data: { ...held.request().postDataJSON(), limits_checked: true },
      });
      assert.ok(saved.ok());
      const headers = { ...editorHeaders(held), "x-rc-setup": saved.headers()["x-rc-setup"] };
      const reportRead = page.waitForResponse(metadata + "/results");
      await held.fulfill({ headers, json: await saved.json() });
      assert.ok((await reportRead).ok());
    } else {
      await held.fulfill({ status: 503, json: { detail: "Optional check failed" } });
    }
    await status.waitFor({ state: "hidden" });
    assert.ok(await retry.isEnabled());
    assert.ok(await gaps.isEnabled());
    assert.deepEqual(launches, []);
  }
  console.log("Retry and recovery waited for limits while manual correction remained available.");
}

// Only the car being corrected can inherit the saved laps before F20.
export async function checkCorrection(page, origin) {
  const button = (name, scope = page) => scope.getByRole("button", { name, exact: true });
  const writes = [];
  await page.route("**/api/**", (route) => {
    const request = route.request();
    if (request.method() === "GET") return route.continue();
    writes.push(request.url());
    return route.abort();
  });
  let original;
  await page.route("**/api/videos/*/editor", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    assert.equal(json.result.cars.length, 1);
    [original] = json.result.cars;
    original.samples.find((sample) => sample.frame === 20).observed = false;
    await route.fulfill({ response, json });
  });
  await page.goto(origin);
  await page.locator(".actRun .actOpen").first().click();
  const report = page.locator("[data-analysis-desk]");
  await report.locator("#slider").fill("20");
  await button("All tools", report).click();
  await button("Frame data").click();
  await page.getByText("Gap at F20", { exact: true }).waitFor();
  await button("Reselect car").click();
  await button("Pick a car to follow").waitFor();
  await page.waitForFunction(() => {
    const video = document.querySelector(".rp-scene video");
    if (video) return !video.seeking && Math.floor(video.currentTime * 20) === 20;
    const img = document.querySelector(".rp-scene img");
    return img?.complete && img.naturalWidth && img.src.endsWith("/frames/20");
  });
  const camera = page.locator(".rp-overlay");
  const { width, height } = await camera.boundingBox();
  const pick = (x) => camera.click({ position: { x: x * width, y: height / 2 } });
  const stopOriginal = button("Stop following " + original.name);
  const other = page.locator(".cp-card[data-picked]").filter({ hasNot: stopOriginal });
  const resume = button("Resume from F20");
  await pick(0.3);
  await resume.waitFor();
  await stopOriginal.waitFor();
  await pick(0.7);
  await button("Follow 2 cars").waitFor();
  await other.locator(".cp-remove").click();
  await resume.waitFor();
  await pick(0.7);
  await button("Follow 2 cars").waitFor();
  await stopOriginal.click();
  assert.equal(await page.locator(".cp-actions .cta").innerText(), "Follow 1 car");
  const confirmation = page.waitForEvent("dialog").then(async (dialog) => {
    await dialog.dismiss();
    assert.equal(dialog.type(), "confirm");
    assert.match(dialog.message(), /^Track 1 car from F20 .*using your selection/);
  });
  await Promise.all([confirmation, button("Follow 1 car").click()]);
  assert.equal(await other.count(), 1);
  assert.deepEqual(writes, []);
  console.log("Only the original car could resume tracking after a correction.");
}
