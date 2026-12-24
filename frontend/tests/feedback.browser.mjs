import assert from "node:assert/strict";
import { editorHeaders } from "./manualLimits.browser.mjs";

export async function checkFeedback(page, origin) {
  // Dismissing a login error must never submit the enclosing form.
  await page.route("**/api/me", (route) => route.fulfill({ status: 401, json: {} }), { times: 1 });
  await page.route("**/api/health", (route) => route.fulfill({ json: { desktop: false } }), { times: 1 });
  let attempts = 0;
  await page.route("**/api/login", (route) => {
    attempts++;
    return route.fulfill({ status: 401, json: { detail: "Test sign-in failed" } });
  });
  await page.goto(origin);
  await page.locator("input[name=username]").fill("fixture");
  await page.locator("input[name=password]").fill("fixture");
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  const login = page.getByRole("alert").filter({ hasText: "Test sign-in failed" });
  const dismiss = login.getByRole("button", { name: "Dismiss" });
  assert.equal(await dismiss.getAttribute("type"), "button");
  await dismiss.press("Enter");
  await login.waitFor({ state: "hidden" });
  assert.equal(attempts, 1);

  // Deliver notice callbacks explicitly, including one already queued when the error arrives.
  await page.addInitScript(() => {
    const schedule = window.setTimeout.bind(window);
    window.noticeTimers = [];
    window.setTimeout = (callback, delay, ...args) => {
      if (delay !== 4700) return schedule(callback, delay, ...args);
      window.noticeTimers.push(callback);
      return schedule(() => {}, delay);
    };
  });
  await page.route("**/api/device", (route) => route.fulfill({
    json: { recommended: "cpu", cuda_available: false, rf_detr: true, reason: "fixture" },
  }));
  let job;
  await page.route("**/api/videos/*/track", (route) => {
    const headers = editorHeaders(route);
    job = { id: "feedback", video_id: headers["x-rc-source"], status: "queued", progress: 0 };
    return route.fulfill({ headers, json: job });
  });
  await page.route("**/api/jobs/feedback", (route) =>
    route.fulfill({ json: { ...job, status: "cancelled" } }));
  await page.route("**/api/videos/*/find?*", (route) =>
    route.fulfill({ status: 503, json: { detail: "Scan unavailable" } }));

  const button = (name, scope = page) => scope.getByRole("button", { name, exact: true });
  await page.goto(origin);
  await page.locator(".actRun .actOpen").first().click();
  await button("Tracking", page.locator("[data-analysis-desk]")).click();
  const hint = page.getByRole("status").filter({ hasText: "Move the playhead and use Set start" });
  const choose = button("Choose part");
  await choose.click();
  await hint.waitFor();
  await choose.click();
  await page.waitForFunction(() => window.noticeTimers.length === 2);
  const expire = () => page.evaluate(() => {
    window.noticeTimers.shift()();
    return new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  });
  await expire();
  assert.ok(await hint.isVisible());
  await expire();
  await hint.waitFor({ state: "hidden" });

  const notice = page.getByRole("status").filter({ hasText: "Canceled. Previous results were kept." });
  async function cancelJob() {
    page.once("dialog", (dialog) => dialog.accept());
    await button("Follow 1 car").click();
    await notice.waitFor();
    await page.waitForFunction(() => window.noticeTimers.length === 1);
  }
  await cancelJob();
  await expire();
  await notice.waitFor({ state: "hidden" });
  await cancelJob();
  await button("Find cars").click();
  const error = page.getByRole("alert").filter({ hasText: "Scan unavailable" });
  await error.waitFor();
  await expire();
  assert.equal(await page.evaluate(() => window.noticeTimers.length), 0);
  assert.ok(await notice.isHidden());
  await button("Dismiss", error).click();
  await error.waitFor({ state: "hidden" });
  assert.ok(await notice.isHidden());
  console.log("Timed notices expired and a later scan error persisted until dismissed.");
}
