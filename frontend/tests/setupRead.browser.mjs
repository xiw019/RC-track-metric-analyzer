import assert from "node:assert/strict";
import { untrackedEditor } from "./limits.browser.mjs";
import { drawLimits } from "./manualLimits.browser.mjs";

const version = "x-rc-setup";
const button = (scope, name) => scope.getByRole("button", { name, exact: true });

async function saveFromPeer(page, url, calibration) {
  const current = await page.request.get(url);
  const response = await page.request.put(url + "/calibration", {
    headers: { [version]: current.headers()[version] },
    data: calibration,
  });
  assert.ok(response.ok());
  assert.deepEqual(await response.json(), calibration);
  return response.headers()[version];
}

function assertConflict(response, expected) {
  assert.equal(response.status(), 409, "The editor accepted a report from a different setup");
  assert.equal(response.headers()["x-rc-conflict"], "setup");
  assert.ok(expected);
  assert.equal(response.request().headers()[version], expected);
}

async function retryDraft(page, url, label) {
  const attempts = [];
  const release = Promise.withResolvers();
  await page.route(url, async (route) => {
    attempts.push(route.request().postDataJSON());
    if (attempts.length > 1) return route.continue();
    await release.promise;
    await route.fulfill({ status: 503, json: { detail: "Write unavailable" } });
  });
  const dialog = page.getByRole("dialog");
  const submit = button(dialog, label);
  const pending = page.waitForRequest(url);
  await submit.click();
  await pending;
  try {
    await page.keyboard.press("Escape");
    await page.keyboard.press("Enter");
    assert.ok(await button(dialog, "Cancel").isDisabled());
    assert.ok(await dialog.locator("footer button:last-child").isDisabled());
  } finally {
    release.resolve();
  }
  await dialog.getByRole("alert").filter({ hasText: "Write unavailable" }).waitFor();
  assert.equal(await page.locator(".banner.warn").count(), 0);
  assert.equal(attempts.length, 1);
  const saved = page.waitForResponse(url);
  await submit.press("Enter");
  assert.ok((await saved).ok());
  await dialog.waitFor({ state: "hidden" });
  assert.equal(attempts.length, 2);
  assert.deepEqual(attempts[1], attempts[0]);
}

export async function checkDialogSaves(page, origin) {
  await page.goto(origin);
  const read = page.waitForResponse("**/api/videos/*/editor");
  await page.locator(".actRun .actOpen").first().click();
  const metadata = await read;
  const original = (await metadata.json()).video.calibration;
  const url = metadata.url().replace(/\/editor$/, "");
  const dialog = page.getByRole("dialog");
  const calibration = url + "/calibration";
  try {
    const desk = page.locator("[data-analysis-desk]");
    await button(desk, "Tracking").click();
    await page.locator("button.track-limits-toggle").click();
    await drawLimits(page, dialog);
    await retryDraft(page, calibration, "Save limits");
    await button(page, "Analysis report").click();
    await button(desk, "Finish line").click();
    await button(dialog, "Clear line").click();
    await retryDraft(page, calibration + "/finish", "Use automatic line");
    const saved = (await (await page.request.get(url)).json()).calibration;
    assert.equal(saved.drive_mask.outer.length, 4);
    assert.deepEqual(saved.finish, []);
    console.log("Pending saves resist Escape. Limits and finish drafts survive 503 and retry once.");
  } finally {
    await saveFromPeer(page, url, original);
  }
}

export async function checkSetupRead(page, origin) {
  await page.goto(origin);
  const open = page.locator(".actRun .actOpen").first();
  const snapshots = [], reports = [], metadata = [], writes = [];
  page.on("response", (response) => {
    const path = new URL(response.url()).pathname;
    if (!path.startsWith("/api/videos/")) return;
    if (response.request().method() !== "GET") writes.push(path);
    else if (path.endsWith("/results")) reports.push(response);
    else if (path.endsWith("/editor")) snapshots.push(response);
    else if (/^\/api\/videos\/[^/]+$/.test(path)) metadata.push(path);
  });

  // Simulate the server rejecting the first snapshot after a real concurrent save.
  let original, url, prior, cleared;
  const editor = "**/api/videos/*/editor";
  await page.route(editor, async (route) => {
    const response = await route.fetch();
    url = response.url().replace(/\/editor$/, "");
    original = (await response.json()).video.calibration;
    assert.equal(original.finish.length, 2);
    prior = response.headers()[version];
    cleared = await saveFromPeer(page, url, { ...original, finish: [] });
    await route.fulfill({ status: 409, headers: { "X-RC-Conflict": "setup" }, json: { detail: "Peer edit" } });
  }, { times: 1 });
  try {
    const first = page.waitForResponse(editor);
    await open.click();
    assert.equal((await first).status(), 409);
    const frame = page.locator("[data-analysis-desk]");
    const place = button(frame, "Place the line");
    await place.waitFor();
    // The peer left no line, so the fresh report times its one lap from the default line.
    await frame.locator('.metricLaps [data-lap$="/7/1"]').waitFor();
    assert.equal(await frame.getByText("No complete laps", { exact: true }).count(), 0);
    assert.equal(snapshots.length, 2);
    assert.equal(reports.length, 0);
    assert.ok(prior && cleared && cleared !== prior);
    assert.equal(snapshots[1].headers()[version], cleared);
    assert.equal(snapshots[1].url(), snapshots[0].url());
    const { video, result } = await snapshots[1].json();
    assert.deepEqual(result.calibration.finish, []);
    assert.equal(result.finish.default, true);
    assert.deepEqual(video.calibration.finish, []);
    assert.deepEqual(writes, []);

    // The driver has no line to clear in the freshly opened editor.
    await place.click();
    const plane = page.locator('.of-modal .cal-plane[data-draw="true"]');
    await plane.locator("img").evaluate((img) => img.decode());
    assert.ok(await button(page.getByRole("dialog"), "Clear line").isDisabled());

    // After committing a new edit, remeasurement must stop on conflict.
    const { width, height } = await plane.boundingBox();
    for (const y of [0.15, 0.4])
      await plane.click({ position: { x: width * 0.42, y: height * y } });
    const finish = url + "/calibration/finish";
    await page.route(url + "/results", async (route) => {
      await saveFromPeer(page, url, original);
      await route.continue();
    }, { times: 1 });
    const saved = page.waitForResponse(finish);
    const refreshed = page.waitForResponse(url + "/results");
    await button(page, "Save finish line").click();
    const committed = await saved;
    assert.ok(committed.ok());
    assert.equal(committed.request().headers()[version], cleared);
    assert.notDeepEqual((await committed.json()).finish, original.finish);
    assertConflict(await refreshed, committed.headers()[version]);
    const alert = page.locator(".report-refresh");
    await alert.getByText("Calibration changed. Reopen this Run before editing.", { exact: true }).waitFor();
    assert.equal(await button(alert, "Refresh report").count(), 0);
    await button(alert, "Back to runs").and(page.locator(":focus")).waitFor();
    await page.keyboard.press("Enter");
    await open.waitFor();
    assert.equal(snapshots.length, 2);
    assert.equal(reports.length, 1);
    assert.deepEqual(metadata, []);
    assert.deepEqual(writes, [new URL(finish).pathname]);
    assert.deepEqual((await (await page.request.get(url)).json()).calibration, original);
    original = null; // The peer has already restored the original fixture.
    console.log("Opening retried one changed setup. Remeasurement stopped without repeating an edit.");
  } finally {
    if (original) await saveFromPeer(page, url, original);
  }
}

export async function checkJobBoundary(page, origin) {
  await page.goto(origin);
  const loaded = page.waitForResponse("**/api/videos/*/editor");
  await page.locator(".actRun .actOpen").first().click();
  await button(page.locator("[data-analysis-desk]"), "Tracking").click();
  const report = await loaded;
  const url = report.url().replace(/\/editor$/, "");
  const { calibration: original, video } = (await report.json()).result;
  const requests = [];
  page.on("request", (request) => {
    if (request.url().startsWith(url) && /\/(track|recover|editor|results|find)$/.test(new URL(request.url()).pathname))
      requests.push(request.url());
  });
  const alert = page.locator(".report-refresh");
  async function blocked(expected) {
    await alert.getByText("Calibration changed. Reopen this Run before editing.", { exact: true }).waitFor();
    await button(alert, "Back to runs").and(page.locator(":focus")).waitFor();
    assert.equal(await button(alert, "Refresh report").count(), 0);
    assert.equal(await button(page, "Follow 1 car").count(), 0);
    assert.deepEqual(requests, expected);
  }
  try {
    const drive_mask = { outer: [[0, 0], [6, 0], [6, 3], [0, 3]], holes: [] };
    await saveFromPeer(page, url, { ...original, drive_mask });
    page.once("dialog", (dialog) => dialog.accept());
    const rejected = page.waitForResponse(url + "/track");
    await button(page, "Follow 1 car").click();
    const response = await rejected;
    assertConflict(response, report.headers()[version]);
    assert.equal(response.request().headers()["x-rc-tracks"], report.headers()["x-rc-tracks"]);
    await blocked([url + "/track"]);
  } finally {
    await saveFromPeer(page, url, original);
  }

  // Resume a job that reports a conflict after admission. No new report was published.
  const job = {
    id: "boundary", video_id: video.id, status: "running", progress: 0,
    session_id: report.headers()["x-rc-session"], run_id: report.headers()["x-rc-run"],
  };
  const jobs = origin + "/api/jobs";
  let failed = false;
  await page.route(jobs, (route) => route.fulfill({ json: [job] }));
  await page.route(jobs + "/" + job.id, (route) => route.fulfill({
    json: failed ? { ...job, status: "error", conflict: "setup", message: "Peer edit" } : job,
  }));
  await page.reload();
  await button(page, "Move it").waitFor();
  assert.deepEqual(requests, [url + "/track", report.url()]);
  failed = true;
  await blocked([url + "/track", report.url()]);
  // On first analysis there is no saved car yet. Never auto-scan behind the alert.
  await page.route(report.url(), (route) => untrackedEditor(route));
  await page.route("**/api/device", (route) => route.fulfill({
    json: { recommended: "cpu", cuda_available: false, rf_detr: true, reason: "fixture" },
  }));
  await page.route(url + "/find?*", (route) => route.abort());
  failed = false;
  const polling = page.waitForRequest(jobs + "/" + job.id);
  await page.reload();
  await polling;
  failed = true;
  await blocked([url + "/track", report.url(), report.url()]);
  await page.keyboard.press("Enter");
  await page.locator(".actRun .actOpen").first().waitFor();
  assert.deepEqual(requests, [url + "/track", report.url(), report.url()]);
  console.log("Stale admission and delayed conflicts stopped the editor without a rescan or resubmission.");
}

export async function checkSetupDuringJob(page, origin) {
  const jobs = origin + "/api/jobs";
  const [session] = await (await page.request.get(origin + "/api/activities")).json();
  const [link] = session.runs[0].sources;
  const url = origin + "/api/videos/" + link.id;
  const original = (await (await page.request.get(url)).json()).calibration;
  const job = { id: "measuring", session_id: session.id, run_id: session.runs[0].id, video_id: link.id, status: "running", progress: 0 };
  let done = false;
  await page.route(jobs, (r) => r.fulfill({ json: [job] }));
  await page.route(jobs + "/" + job.id, (r) =>
    r.fulfill({ json: done ? { ...job, status: "done" } : job }));

  // While a projection is pending, Cancel must not silently drop the command.
  const gate = Promise.withResolvers();
  const cancel = jobs + "/" + job.id + "/cancel";
  await page.route(url + "/editor", (route) => untrackedEditor(route), { times: 1 });
  await page.route(url + "/overhead", async (route) => {
    await gate.promise;
    await route.fulfill({ status: 503, json: { detail: "Unavailable" } });
  }, { times: 1 });
  await page.route(cancel, (route) => route.fulfill({ json: {} }), { times: 1 });
  await page.goto(origin);
  await Promise.all([page.waitForRequest(url + "/overhead"), button(page, "Move it").click()]);
  const stop = button(page, "Cancel");
  assert.ok(await stop.isDisabled());
  gate.resolve();
  await Promise.all([page.waitForRequest(cancel), stop.click()]);

  // Finish the simulated job while the real finish-line save is in flight.
  const readings = [];
  page.on("response", (r) => {
    if (r.url() === url + "/editor" || r.url() === url + "/results") readings.push(r);
  });
  try {
    await page.goto(origin);
    await button(page, "Move it").click();
    await button(page.getByRole("dialog"), "Clear line").click();
    const finish = url + "/calibration/finish";
    await page.route(finish, (route) => {
      done = true;
      return route.continue();
    }, { times: 1 });
    const write = page.waitForResponse(finish);
    await button(page, "Use automatic line").click();
    const committed = await write;
    assert.ok(committed.ok());
    const current = committed.headers()[version];
    assert.equal(readings[0].url(), url + "/editor");
    assert.ok(current && current !== readings[0].headers()[version]);
    await button(page.locator("[data-analysis-desk]"), "Place the line").waitFor();
    assert.ok(readings.length >= 2);
    for (const response of readings.slice(1)) {
      assert.equal(response.url(), url + "/results");
      assert.equal(response.request().headers()[version], current);
      assert.equal(response.headers()[version], current);
      assert.deepEqual((await response.json()).calibration.finish, []);
    }

    // A peer change after job admission must not silently replace the editor's setup.
    done = false;
    await page.reload();
    await button(page, "Place the line").waitFor();
    const latest = await saveFromPeer(page, url, original);
    assert.notEqual(latest, current);
    const reloaded = page.waitForResponse(url + "/results");
    done = true;
    assertConflict(await reloaded, current);
    const alert = page.locator(".report-refresh");
    await alert.getByText("Calibration changed. Reopen this Run before editing.", { exact: true }).waitFor();
    assert.equal(await button(alert, "Refresh report").count(), 0);
    assert.equal(await page.locator("[data-analysis-desk]").count(), 0);
    console.log("Job completion used the driver's new finish and rejected a peer setup change.");
  } finally {
    const final = (await (await page.request.get(url)).json()).calibration;
    if (!final.finish.length) await saveFromPeer(page, url, original);
  }
}
