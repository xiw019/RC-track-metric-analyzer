import assert from "node:assert/strict";
import { untrackedEditor } from "./limits.browser.mjs";
import { editorHeaders } from "./manualLimits.browser.mjs";

const job = { id: "messages", status: "queued", progress: 0 };
const submitted = (route) => {
  const headers = editorHeaders(route);
  job.video_id = headers["x-rc-source"];
  return route.fulfill({ headers, json: job });
};

// A first analysis has no results to keep, no video yet and possibly no car finder.
export async function checkDriverMessages(page, origin) {
  const button = (name, scope = page) => scope.getByRole("button", { name, exact: true });
  const message = (text) => page.getByText(text, { exact: true });
  await page.route("**/api/device", (route) => route.fulfill({
    json: { recommended: "cpu", cuda_available: false, rf_detr: false, reason: "fixture" },
  }));
  await page.route("**/api/videos/*/editor", (route) => untrackedEditor(route), { times: 1 });
  const preview = Promise.withResolvers();
  await page.route("**/api/videos/*/preview", (route) => preview.resolve(route), { times: 1 });
  await page.goto(origin);
  await page.locator(".actRun .actOpen").first().click();
  const held = await preview.promise;
  await message("Preparing video…").waitFor();
  assert.ok(await button("Play").isDisabled());
  const missing = message("The car finder is not installed. Click each car in the picture to pick it.");
  await missing.waitFor();
  assert.equal(await button("Find cars").count(), 0);
  await button("简体中文").click();
  await message("正在准备视频…").waitFor();
  await message("未安装车辆检测器。请在画面中逐一点选车辆。").waitFor();
  await button("English").click();
  await missing.waitFor();
  await held.continue();
  await message("Preparing video…").waitFor({ state: "hidden" });
  assert.ok(await button("Play").isEnabled());

  await page.route("**/api/videos/*/track", submitted);
  await page.route("**/api/jobs/messages", (route) => route.fulfill({ json: { ...job, status: "cancelled" } }));
  await page.locator(".rp-overlay").click();
  await button("Follow 1 car").click();
  await message("Canceled. No results were saved.").waitFor();
  assert.equal(await message("Canceled. Previous results were kept.").count(), 0);
}

// The outcome of a scan must be readable over the report, without blocking it.
export async function checkGapScan(page, origin) {
  const button = (name, scope = page) => scope.getByRole("button", { name, exact: true });
  let version;
  await page.route("**/api/videos/*/editor", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    version = response.headers()["x-rc-tracks"];
    for (const row of json.result.cars[0].samples.slice(40, 45)) row.observed = false;
    await route.fulfill({ response, json });
  });
  await page.route("**/api/videos/*/results", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    json.cars[0].samples[41].observed = false;
    await route.fulfill({ response, json });
  });
  await page.route("**/api/videos/*/recover", submitted);
  await page.route("**/api/jobs/messages", (route) => route.fulfill({
    json: { ...job, status: "done", progress: 1, tracks_version: version },
  }));
  await page.goto(origin);
  await page.locator(".actRun .actOpen").first().click();
  const desk = page.locator("[data-analysis-desk]");
  await button("Tracking", desk).click();
  await button("Scan gaps").click();
  const outcome = page.getByRole("status").filter({ hasText: "Gap scan finished. Recovered 4 of 5 missed frames." });
  await outcome.waitFor();
  assert.notEqual(await desk.evaluate((node) => getComputedStyle(node).pointerEvents), "none");
  await button("Dismiss", outcome).click();
  await outcome.waitFor({ state: "hidden" });
  console.log("First run, missing finder, video preparation and gap scan messages passed.");
}

// The oval passes close to a narrower outline twice and disappears there.
export async function checkPartialTrack(page, origin) {
  const button = (name, scope = page) => scope.getByRole("button", { name, exact: true });
  await page.route("**/api/videos/*/editor", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    const { result, video } = json;
    const rows = result.cars[0].samples;
    const top = Math.min(...rows.map((row) => row.world[1]));
    const outer = [[-1, top + 0.3], [9, top + 0.3], [9, 5], [-1, 5]];
    for (const row of rows) if (row.world[1] < top + 0.3) row.observed = false;
    result.limits_applied = true;
    result.calibration.drive_mask = video.calibration.drive_mask = { outer, holes: [] };
    await route.fulfill({ response, json });
  });
  await page.goto(origin);
  await page.locator(".actRun .actOpen").first().click();
  const notice = page.getByRole("alert").filter({ hasText: "Part of the track is not covered" });
  await notice.waitFor();
  await button("Extend track limits", notice).click();
  await page.getByRole("heading", { name: "Track limits" }).waitFor();
  await button("Close track limits").click();
  await page.locator("nav.stepper").getByRole("button", { name: "Cars" }).click();
  await notice.waitFor();
  await button("简体中文").click();
  await page.getByRole("alert").filter({ hasText: "赛道边界未覆盖全部赛道" })
    .getByText("车辆在越过赛道边界处丢失", { exact: false }).waitFor();
  await button("扩大赛道边界").waitFor();
  await button("English").click();
  await button("Dismiss", notice).click();
  await notice.waitFor({ state: "hidden" });

  // The saved outline changed after this tracking. The page must offer tracking, not only the old report.
  await page.unroute("**/api/videos/*/editor");
  await page.route("**/api/videos/*/editor", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    json.result.limits = null;
    json.result.calibration.drive_mask = json.video.calibration.drive_mask =
      { outer: [[-1, -1], [9, -1], [9, 5], [-1, 5]], holes: [] };
    await route.fulfill({ response, json });
  });
  await page.goto(origin);
  await page.locator(".actRun .actOpen").first().click();
  const old = page.getByRole("alert").filter({ hasText: "These results use the previous track limits" });
  await old.waitFor();
  assert.equal(await button("Dismiss", old).count(), 0);
  await button("Track setup", page.locator("[data-analysis-desk]")).click();
  await old.waitFor();
  const questions = [];
  page.on("dialog", (dialog) => {
    questions.push(dialog.message());
    void dialog.dismiss();
  });
  await button("Track again", page.locator(".flow-actions")).click();
  await page.locator("nav.stepper [aria-current]").filter({ hasText: "Cars" }).waitFor();
  assert.match(questions[0], /using the saved boxes/);
  await old.waitFor();
  console.log("An outline that cuts through the track is explained and leads to the limits editor.");
}
