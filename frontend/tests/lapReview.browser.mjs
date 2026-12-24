import assert from "node:assert/strict";

async function checkTheaterFallback(page, camera) {
  const map = page.getByRole("region", { name: "Overhead track view" });
  for (const [player, enter, exit] of [
    [camera, "Fullscreen camera", "Exit fullscreen camera"],
    [map, "Full screen", "Exit full screen"],
  ]) {
    // An embedded browser may reject fullscreen even after a user gesture.
    await player.evaluate((el) => {
      el.requestFullscreen = () => Promise.reject(new DOMException("Denied", "NotAllowedError"));
    });
    const button = (name) => player.getByRole("button", { name, exact: true });
    await button(enter).click();
    await button(exit).waitFor();
    assert.equal(await player.evaluate((el) => getComputedStyle(el).position), "fixed");
    await page.keyboard.press("Escape");
    await button(enter).waitFor();
    await button(enter).click();
    await button(exit).click();
    await button(enter).waitFor();
    await player.evaluate((el) => { delete el.requestFullscreen; });
  }
}

export async function checkLapReview(page, origin) {
  const response = page.waitForResponse("**/api/videos/*/editor");
  await page.goto(origin);
  await page.locator(".actRun .actOpen").first().click();
  const { cars: [car], video } = (await (await response).json()).result;
  const [first, second] = car.laps;
  assert.equal(first.end_frame, second.start_frame);
  await page.locator("[data-analysis-desk]").getByRole("button", { name: "All tools", exact: true }).click();
  await page.locator("summary").filter({ hasText: "Session details" }).click();
  const bars = page.locator(".lap-bars button");
  assert.equal(await bars.first().getAttribute("data-kind"), "top");
  await page.locator("summary").filter({ hasText: "More data" }).click();
  const full = page.locator(".lt-full");
  const laps = page.locator(".lt-lap");
  const clock = page.locator(".lt-clock strong");
  const camera = page.getByRole("region", { name: "Camera replay" });
  const rate = camera.getByRole("combobox", { name: "Playback speed" });
  assert.equal(await rate.inputValue(), "0.5");
  await rate.selectOption("0.25");
  assert.equal(await full.getAttribute("aria-pressed"), "true");
  await checkTheaterFallback(page, camera);

  await bars.nth(1).press("Enter");
  assert.equal(await laps.nth(1).getAttribute("aria-pressed"), "true");
  await camera.getByRole("button", { name: "Pause", exact: true }).waitFor();
  await page.waitForFunction(() => document.querySelector(".race-player video")?.playbackRate === 0.25);
  const slider = page.getByRole("slider", { name: /playback position/i });
  const loop = camera.getByRole("button", { name: "Loop", exact: true });
  await slider.fill(String(second.end_frame - 3));
  await loop.click();
  await camera.getByRole("button", { name: "Play", exact: true }).click();
  await page.waitForFunction(({ start_frame, end_frame, fps }) => {
    const v = document.querySelector(".race-player video");
    return !v.paused && !v.seeking && v.currentTime * fps >= start_frame &&
      v.currentTime * fps < (start_frame + end_frame) / 2;
  }, { ...second, fps: video.fps });
  await loop.click();
  await page.locator(".lt-best").press("Enter");
  await slider.fill(String(first.end_frame));
  await camera.getByRole("button", { name: "Play", exact: true }).waitFor();
  assert.equal(await laps.first().getAttribute("aria-current"), "time");
  assert.equal(await clock.innerText(), first.lap_time.toFixed(3) + " s");

  // At the same crossing the full Run has already entered the second lap.
  await full.press("Enter");
  assert.equal(await rate.inputValue(), "0.25");
  assert.equal(await laps.nth(1).getAttribute("aria-current"), "time");
  const elapsed = second.start_frame / video.fps - second.start_time;
  assert.equal(await clock.innerText(), elapsed.toFixed(3) + " s");
  const records = page.getByRole("region", { name: "Car records" });
  await records.getByRole("button", { name: "Replay " + car.name + " lap " + second.lap_number }).click();
  assert.equal(await laps.nth(1).getAttribute("aria-pressed"), "true");
  await records.getByRole("button", { name: /Best / }).click();
  assert.equal(await laps.first().getAttribute("aria-pressed"), "true");
  await records.getByRole("button", { name: "Full session" }).click();
  assert.equal(await full.getAttribute("aria-pressed"), "true");
  await page.getByRole("tab", { name: "Compare", exact: true }).click();
  const comparison = `${car.name} lap ${first.lap_number} against ${car.name} lap ${second.lap_number}`;
  await page.getByRole("heading", { name: comparison, exact: true }).waitFor();
  console.log("Fastest lap, shared crossing and single-car comparison passed.");
}
