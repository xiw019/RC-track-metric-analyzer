import assert from "node:assert/strict";

export async function checkLapReview(page, origin) {
  const response = page.waitForResponse((r) => r.url().endsWith("/results"));
  await page.goto(origin);
  await page.locator(".actRun .actOpen").first().click();
  const { cars: [car], video } = await (await response).json();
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
  assert.equal(await full.getAttribute("aria-pressed"), "true");

  await bars.nth(1).press("Enter");
  assert.equal(await laps.nth(1).getAttribute("aria-pressed"), "true");
  await page.locator(".lt-best").press("Enter");
  const slider = page.getByRole("slider", { name: /playback position/i });
  await slider.fill(String(first.end_frame));
  assert.equal(await laps.first().getAttribute("aria-current"), "time");
  assert.equal(await clock.innerText(), first.lap_time.toFixed(3) + " s");

  // At the same crossing the full Run has already entered the second lap.
  await full.press("Enter");
  assert.equal(await laps.nth(1).getAttribute("aria-current"), "time");
  const elapsed = second.start_frame / video.fps - second.start_time;
  assert.equal(await clock.innerText(), elapsed.toFixed(3) + " s");
  await page.getByRole("tab", { name: "Compare", exact: true }).click();
  const comparison = `${car.name} lap ${first.lap_number} against ${car.name} lap ${second.lap_number}`;
  await page.getByRole("heading", { name: comparison, exact: true }).waitFor();
  console.log("Fastest lap, shared crossing and single-car comparison passed.");
}
