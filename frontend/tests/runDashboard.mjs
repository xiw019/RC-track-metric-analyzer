import { checkVehicleConflict } from "./vehicleConflict.browser.mjs";
import assert from "node:assert/strict";
import { checkLongRuns } from "./longRuns.browser.mjs";
import { checkLongLaps } from "./longLaps.browser.mjs";
import { checkLiveReview } from "./liveReview.browser.mjs";
import { checkSessionRail } from "./sessionRail.browser.mjs";
import { checkSavedTiming } from "./savedTiming.browser.mjs";
import { checkSummaryReturn } from "./summaryReturn.browser.mjs";
import { checkCameraSession } from "./cameraSession.browser.mjs";
import { chromium } from "playwright-core";

const origin = process.argv[2];
assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);

async function checkLateCameraRecovery(page) {
  const url = origin + "/api/activities";
  const [first] = await (await page.request.get(url)).json();
  const response = await page.request.post(url, {
    data: { name: "Other practice", date: first.date },
  });
  assert.equal(response.status(), 201);
  const other = await response.json();
  await page.route(url, (r) => r.fulfill({ json: [first, other] }));
  const wrongRun = [];
  page.on("request", (req) => {
    if (req.url().includes("/practice/" + other.id + "/runs/"))
      wrongRun.push(req.url());
  });
  // The camera is detected after a saved Run opens, then ends before rejoin.
  let release;
  const opened = new Promise((resolve) => { release = resolve; });
  await page.route("**/api/live", async (route) => {
    await opened;
    await route.fulfill({ json: { state: "live", activity_id: other.id } });
  }, { times: 1 });
  await page.route("**/api/live/devices", (r) => r.fulfill({ json: { devices: [] } }));
  await page.goto(origin);
  await page.getByRole("button", { name: "Open run", exact: true }).first().click();
  await page.locator(".runSummary tbody tr").first().waitFor();
  release();
  await page.locator("#timingMode").waitFor();
  await page.getByRole("button", { name: "Close", exact: true }).click();
  await page.getByRole("heading", { name: other.name, exact: true }).waitFor();
  assert.deepEqual(wrongRun, []);
}

const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage({
    viewport: { width: 1366, height: 768 },
  });
  page.setDefaultTimeout(8500);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  let detailReads = 0,
    lookups = 0;
  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (path.endsWith("/vehicles") && request.method() === "GET")
      detailReads++;
    if (path.endsWith("/video")) lookups++;
  });
  const home = page.locator("section.activities");
  const heading = home.locator(".sessionDashboard > summary");
  const dash = home.locator(".dashBody");
  const summaries = dash.locator(".dashCar > summary");
  const dialog = home.getByRole("dialog");
  const button = (name, scope = page) =>
    scope.getByRole("button", { name, exact: true });
  const car = dash.getByLabel("Compare by car");
  const run = dash.getByLabel("Filter by run");
  const expectTotals = async (i, values) => {
    const cells = summaries.nth(i).locator(":scope > span");
    assert.deepEqual(
      await cells.evaluateAll((nodes) =>
        nodes.map((n) => n.lastChild.textContent),
      ),
      values,
    );
  };
  await page.goto(origin);
  await heading.waitFor();
  assert.equal(detailReads, 0);
  await heading.press("Enter");
  await summaries.nth(2).waitFor();
  assert.equal(detailReads, 0, "Standings should not load identity history or training data");
  assert.equal(lookups, 0);
  await expectTotals(0, ["2", "3", "2.000", "2.500"]);
  await expectTotals(2, ["1", "0", "—", "—"]);
  const id = await car.locator("option").nth(1).getAttribute("value");
  await run.selectOption({ index: 1 });
  await expectTotals(0, ["1", "2", "2.000", "2.000"]);
  await dash.getByRole("checkbox").check();
  await dash.getByText("No matching stints", { exact: true }).waitFor();
  await run.selectOption({ index: 0 });
  await summaries.nth(1).waitFor();
  await expectTotals(0, ["1", "1", "7.000", "7.000"]);
  await expectTotals(1, ["1", "1", "1.000", "1.000"]);
  await button("Reset", dash).click();
  await car.selectOption(id);
  await summaries.first().press("Enter");
  const laps = dash.locator(".dashStint > .vlBar button");
  await laps.nth(2).waitFor();
  assert.equal(lookups, 0);
  await laps.first().press("Enter");
  const video = dialog.locator("video");
  const slider = dialog.getByRole("slider");
  await video.waitFor();
  const firstPart = await video.elementHandle();
  assert.equal(await slider.getAttribute("min"), "15");
  const pause = button("Pause", dialog);
  await pause.focus();
  await dialog
    .locator('button[aria-pressed="true"]')
    .filter({ hasText: "1.50 s" })
    .waitFor();
  assert.ok(await firstPart.evaluate((v) => !v.isConnected && !v.hasAttribute("src") && v.paused));
  await firstPart.dispose();
  assert.ok(await pause.evaluate((el) => el === document.activeElement));
  await button("Play", dialog).waitFor();
  assert.equal(await slider.getAttribute("max"), "44");
  assert.equal(await slider.getAttribute("aria-valuetext"), "2.97 s");
  await button("Play", dialog).press("Space");
  await dialog
    .locator('button[aria-pressed="true"]')
    .filter({ hasText: "0.00 s" })
    .waitFor();
  await pause.press("Space");
  await slider.press("Home");
  assert.equal(await slider.getAttribute("aria-valuetext"), "0.00 s");
  await page.keyboard.press("Escape");
  await dialog.waitFor({ state: "hidden" });
  assert.ok(await laps.first().evaluate((el) => el === document.activeElement));
  await laps.nth(1).click();
  await dialog.getByText(/Only part of this lap/).waitFor();
  await button("Close", dialog).click();
  await page.setViewportSize({ width: 360, height: 800 });
  await button("简体中文").click();
  await home.getByText("场次看板", { exact: true }).waitFor();
  await laps.nth(2).press("Enter");
  await dialog.getByText("本圈没有可用的录像。").waitFor();
  assert.equal(await video.count(), 0);
  for (const region of [dash, dialog])
    assert.ok(await region.evaluate((el) => el.scrollWidth <= el.clientWidth));
  await button("关闭", dialog).click();
  await button("English").click();
  await page.setViewportSize({ width: 1366, height: 768 });
  await button("Reset", dash).click();
  await home.getByText("Practice history", { exact: true }).click();
  await home.locator(".vlHistory .actAssets > summary").nth(2).click();
  async function assign(vehicle) {
    const stint = home.locator(".vlHistory");
    await stint.getByLabel("Vehicle identity", { exact: true }).selectOption(vehicle);
    await button("Assign", stint).click();
  }
  const moved = page.waitForResponse(
    (r) => r.url().endsWith("/vehicles?source=live") && r.request().method() === "PATCH",
  );
  await assign(id);
  assert.equal((await moved).status(), 200);
  await summaries.nth(2).waitFor({ state: "detached" });
  await expectTotals(0, ["3", "4", "1.000", "1.500"]);
  await home.getByText("Vehicle library", { exact: true }).click();
  await button("Undo assignment").click();
  await summaries.nth(2).waitFor();
  await expectTotals(0, ["2", "3", "2.000", "2.500"]);
  assert.equal(detailReads, 1);
  // A failed roster refresh must not resurrect pre-edit totals on a later read.
  const standings = "**/api/activities/*/standings";
  await page.route(standings, (route) => route.fulfill({ status: 503, json: { detail: "Busy" } }), { times: 1 });
  await assign(id);
  const board = home.locator(".sessionDashboard");
  await board.getByRole("alert").waitFor();
  const pending = Promise.withResolvers();
  await page.route(standings, (route) => pending.resolve(route), { times: 1 });
  await button("Undo assignment").click();
  await board.getByRole("status").waitFor();
  const request = await pending.promise;
  try {
    assert.equal(await summaries.count(), 0);
  } finally {
    await request.continue();
  }
  await summaries.nth(2).waitFor();
  await expectTotals(0, ["2", "3", "2.000", "2.500"]);
  await heading.press("Space");
  await dash.waitFor({ state: "detached" });
  await page.reload();
  await heading.press("Enter");
  await summaries.nth(2).waitFor();
  await expectTotals(0, ["2", "3", "2.000", "2.500"]);
  await checkLiveReview({ page, home, button });
  for (const check of [
    checkLateCameraRecovery,
    checkLongLaps,
    checkSessionRail,
    checkCameraSession,
    checkSavedTiming,
    checkSummaryReturn,
    checkLongRuns,
    checkVehicleConflict,
  ]) {
    const fresh = await browser.newPage({ viewport: { width: 1366, height: 768 } });
    fresh.setDefaultTimeout(8500);
    fresh.on("pageerror", (e) => errors.push(e.message));
    await check(fresh, origin);
    await fresh.close();
  }
  assert.deepEqual(errors, []);
  console.log(
    "Session dashboard totals, corrections, filters, bilingual keyboard and rotated lap playback passed.",
  );
} finally {
  // Chrome can hang while closing. Playwright kills it when this process exits.
  await Promise.race([browser.close(), new Promise((done) => setTimeout(done, 5000))]);
}
process.exit();
