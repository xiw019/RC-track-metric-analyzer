import assert from "node:assert/strict";
import { untrackedEditor } from "./limits.browser.mjs";
import { editorHeaders } from "./manualLimits.browser.mjs";

const enableDetector = (page) => page.route("**/api/device", (route) => route.fulfill({
  json: { recommended: "cpu", cuda_available: false, rf_detr: true, reason: "fixture" },
}));

export async function checkFirstScan(page, origin) {
  await enableDetector(page);
  await page.route("**/api/videos/*/editor", (route) => untrackedEditor(route, true));
  const scans = [];
  await page.route("**/api/videos/*/find?*", (route) => {
    scans.push(route.request().headers()["x-rc-setup"]);
    return route.fulfill({ status: 409, headers: { "X-RC-Conflict": "setup" }, json: { detail: "Peer edit" } });
  });
  for (const outcome of ["checked", "failed"]) {
    const check = Promise.withResolvers();
    await page.route("**/api/videos/*/calibration/backfill-limits", (route) => check.resolve(route), { times: 1 });
    await page.goto(origin);
    await page.locator(".actRun .actOpen").first().click();
    const held = await check.promise;
    const before = editorHeaders(held);
    const manual = page.getByRole("button", { name: "Add manually", exact: true });
    await manual.waitFor();
    assert.ok(await manual.isEnabled());
    assert.equal(scans.length, 0);
    if (outcome === "checked") {
      await held.fulfill({
        headers: { ...before, "x-rc-setup": "checked" },
        json: { ...held.request().postDataJSON(), limits_checked: true },
      });
    } else {
      await held.fulfill({ status: 503, json: { detail: "Optional check failed" } });
    }
    const alert = page.locator(".report-refresh");
    await alert.getByRole("button", { name: "Back to runs" }).and(page.locator(":focus")).waitFor();
    await page.keyboard.press("Enter");
    await page.locator(".actRun .actOpen").first().waitFor();
    assert.deepEqual(scans.splice(0), [outcome === "checked" ? "checked" : before["x-rc-setup"]]);
  }
  console.log("First scan waited for the outline, released on failure and stopped on conflict.");
}

// Exercise the actual player and picker with two repeatable detector suggestions.
export async function checkSelectionScan(page, origin) {
  const scans = [], checks = [];
  page.on("request", (request) => {
    if (request.method() === "HEAD" && request.url().endsWith("/setup"))
      checks.push(request.headers()["x-rc-setup"]);
  });
  await enableDetector(page);
  await page.route("**/api/videos/*/find?*", (route) => {
    const params = new URL(route.request().url()).searchParams;
    assert.ok(route.request().headers()["x-rc-setup"]);
    scans.push([params.get("frame"), params.get("start_frame")]);
    return route.fulfill({
      headers: editorHeaders(route),
      json: {
        device: "cpu",
        candidates: params.get("start_frame") === "30" ? [
          { bbox: [38, 25, 20, 17], x: 48, y: 34, score: 0.9 },
          { bbox: [54, 25, 20, 17], x: 64, y: 34, score: 0.85 },
        ] : [
          { bbox: [30, 25, 20, 17], x: 40, y: 34, score: 0.9 },
          { bbox: [86, 80, 20, 17], x: 96, y: 88, score: 0.85 },
        ],
      },
    });
  });
  const button = (name, scope = page) => scope.getByRole("button", { name, exact: true });
  await page.goto(origin);
  const opened = page.waitForResponse("**/api/videos/*/editor");
  await page.locator(".actRun .actOpen").first().click();
  const setup = (await opened).headers()["x-rc-setup"];
  await button("Tracking", page.locator("[data-analysis-desk]")).click();
  await button("Find cars").click();
  const cards = page.locator(".cp-suggestion");
  const slider = page.getByRole("slider", { name: "Playback position" });
  await cards.first().waitFor();

  // Editing a draft while a pick is waiting must not restore the previous array.
  const pendingPick = Promise.withResolvers();
  await page.route("**/api/videos/*/setup", (route) => pendingPick.resolve(route), { times: 1 });
  await cards.first().click();
  const held = await pendingPick.promise;
  assert.ok(await cards.last().locator("..").isDisabled());
  assert.ok(await button("Add manually").isEnabled());
  const input = page.locator(".cp-card input").first();
  await input.fill("Edited during pick");
  await input.press("Enter");
  await held.fulfill({ status: 204, headers: editorHeaders(held) });
  await button("Look again").waitFor();
  assert.equal(await input.inputValue(), "Edited during pick");
  assert.equal(await cards.count(), 2);

  // Manual selection cancels even a scan that would deliver a conflict.
  const pendingScan = Promise.withResolvers();
  await page.route("**/api/videos/*/find?*", (route) => pendingScan.resolve(route), { times: 1 });
  await button("Look again").click();
  const late = await pendingScan.promise;
  await button("Add manually").click();
  await late.fulfill({ status: 409, headers: { "X-RC-Conflict": "setup" }, json: { detail: "Late" } });
  await button("Cancel").waitFor();
  const draftTime = page.getByLabel("Analysis start time", { exact: true });
  const initial = await draftTime.inputValue();
  await draftTime.fill("F32");
  await draftTime.press("Escape");
  assert.equal(await draftTime.inputValue(), initial);
  assert.ok(await button("Cancel").isVisible(), "Time input Escape must preserve manual selection");
  await page.keyboard.press("Escape");
  await button("Find cars").waitFor();
  assert.equal(await cards.count(), 0);
  assert.equal(await page.locator(".report-refresh").count(), 0);
  await slider.fill("20");
  await page.waitForFunction(() => {
    const video = document.querySelector(".rp-scene video");
    if (video) return !video.seeking && Math.floor(video.currentTime * 20) === 20;
    const img = document.querySelector(".rp-scene img");
    return img?.complete && img.naturalWidth && img.src.endsWith("/frames/20");
  });
  const camera = page.locator(".rp-overlay");
  async function checkSuggestion(number) {
    assert.deepEqual(await cards.allTextContents(), [number]);
    assert.deepEqual(await camera.locator("text").filter({ hasText: /^#\d+$/ }).allTextContents(), [number]);
  }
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
  await page.locator(".cp-remove").first().waitFor();
  assert.match(await start.getAttribute("title"), /^F30 /);
  await checkSuggestion("#2");
  // The new #1 matches the selected car at x=30..50. At x=56 both
  // detections overlap, but only #2 is drawn and can accept a click.
  const rescan = page.waitForResponse("**/api/videos/*/find?*");
  await button("Look again").click();
  await rescan;
  await button("Look again").waitFor();
  await checkSuggestion("#2");
  const overlap = await camera.boundingBox();
  await camera.click({ position: { x: overlap.width * 56 / 320, y: overlap.height * 34 / 180 } });
  await page.locator(".cp-remove").nth(1).waitFor();
  await camera.locator('g[opacity="1"] rect[x="54"]').first().waitFor();
  assert.deepEqual(checks, [setup, setup, setup]);
  assert.equal(await page.locator(".cp-remove").count(), 2);
  assert.equal(await cards.count(), 0);
  assert.deepEqual(scans, [["0", "0"], ["20", "20"], ["30", "0"], ["30", "30"]]);
  // A peer redraws limits after the scan. Clicking the overlay must check the
  // same setup as a card, without requesting another detection or report.
  await page.locator(".cp-remove").first().click();
  await cards.first().waitFor();
  await checkSuggestion("#1");
  const url = (await opened).url().replace(/\/editor$/, "");
  const original = (await (await page.request.get(url)).json()).calibration;
  const peer = await page.request.put(url + "/calibration", {
    headers: { "X-RC-Setup": setup },
    data: { ...original, drive_mask: { outer: [[7, 13], [13, 13], [13, 17], [7, 17]], holes: [] } },
  });
  assert.ok(peer.ok());
  try {
    const check = page.waitForResponse(url + "/setup");
    const size = await camera.boundingBox();
    await camera.click({ position: { x: size.width * 40 / 320, y: size.height * 34 / 180 } });
    const rejected = await check;
    assert.equal(rejected.status(), 409);
    assert.equal(rejected.headers()["x-rc-conflict"], "setup");
    const alert = page.locator(".report-refresh");
    await button("Back to runs", alert).and(page.locator(":focus")).waitFor();
    assert.equal(await cards.count(), 0);
    assert.equal(scans.length, 4);
    assert.deepEqual(checks, Array(4).fill(setup));
  } finally {
    const restored = await page.request.put(url + "/calibration", {
      headers: { "X-RC-Setup": peer.headers()["x-rc-setup"] }, data: original,
    });
    assert.ok(restored.ok());
  }
  console.log("Manual cancellation, draft edits, two picks and a stale overlay passed.");
}
