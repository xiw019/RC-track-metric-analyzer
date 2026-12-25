import assert from "node:assert/strict";

import { editorHeaders } from "./manualLimits.browser.mjs";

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
  await button("Tracking", report).click();
  await button("Next gap").click();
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
