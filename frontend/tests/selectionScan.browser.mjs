import assert from "node:assert/strict";
import { editorHeaders } from "./manualLimits.browser.mjs";

// Exercise the actual player and picker with two repeatable detector suggestions.
export async function checkSelectionScan(page, origin) {
  const scans = [];
  await page.route("**/api/device", (route) => route.fulfill({
    json: { recommended: "cpu", cuda_available: false, rf_detr: true, reason: "fixture" },
  }));
  await page.route("**/api/videos/*/find?*", (route) => {
    const params = new URL(route.request().url()).searchParams;
    scans.push([params.get("frame"), params.get("start_frame")]);
    return route.fulfill({
      headers: editorHeaders(route),
      json: {
        device: "cpu",
        candidates: [
          { bbox: [30, 25, 20, 17], x: 40, y: 34, score: 0.9 },
          { bbox: [86, 80, 20, 17], x: 96, y: 88, score: 0.85 },
        ],
      },
    });
  });
  const button = (name, scope = page) => scope.getByRole("button", { name, exact: true });
  await page.goto(origin);
  await page.locator(".actRun .actOpen").first().click();
  await button("Tracking", page.frameLocator("iframe")).click();
  await button("Find cars").click();
  const cards = page.locator(".cp-suggestion");
  const slider = page.getByRole("slider", { name: "Playback position" });
  await cards.first().waitFor();
  await slider.fill("20");
  await page.waitForFunction(() => {
    const video = document.querySelector(".rp-scene video");
    if (video) return !video.seeking && Math.floor(video.currentTime * 20) === 20;
    const img = document.querySelector(".rp-scene img");
    return img?.complete && img.naturalWidth && img.src.endsWith("/frames/20");
  });
  const camera = page.locator(".rp-overlay");
  const bounds = await camera.boundingBox();
  const approval = page.waitForEvent("dialog").then(async (dialog) => {
    await dialog.accept();
    assert.match(dialog.message(), /^Changing the start frame/);
  });
  await Promise.all([approval, camera.click({
    position: { x: bounds.width * 0.6, y: bounds.height * 0.52 },
  })]);
  const start = page.getByLabel("Analysis start time", { exact: true });
  assert.match(await start.getAttribute("title"), /^F20 /);
  await slider.fill("0");
  assert.equal(await cards.count(), 0);
  await button("Find cars").click();
  await cards.first().waitFor();
  assert.equal(await slider.inputValue(), "20");

  await page.locator(".cp-redraw").first().click();
  await page.locator(".cp-card input").first().click();
  assert.equal(await cards.count(), 0);
  assert.equal(await button("Find cars").count(), 0);
  assert.equal(await button("Look again").count(), 0);
  await page.keyboard.press("Escape");
  await cards.first().waitFor();
  assert.equal(await cards.count(), 2);

  // With no anchored selection the first pick moves the start to the playhead.
  await page.locator(".cp-remove").first().click();
  await button("Whole video").click();
  await slider.fill("30");
  await button("Find cars").click();
  await cards.first().click();
  assert.match(await start.getAttribute("title"), /^F30 /);
  assert.equal(await cards.count(), 1);
  await cards.first().click();
  assert.equal(await page.locator(".cp-remove").count(), 2);
  assert.equal(await cards.count(), 0);
  assert.deepEqual(scans, [["0", "0"], ["20", "20"], ["30", "0"]]);
  console.log("Changing start, manual redraw, Escape and two picks from one scan passed.");
}
