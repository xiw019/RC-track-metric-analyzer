import assert from "node:assert/strict";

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

export async function checkSetupRead(page, origin) {
  await page.goto(origin);
  const open = page.locator(".actRun .actOpen").first();
  const metadata = [], reports = [], writes = [];
  page.on("response", (response) => {
    const path = new URL(response.url()).pathname;
    if (!path.startsWith("/api/videos/")) return;
    if (response.request().method() !== "GET") writes.push(path);
    else if (path.endsWith("/results")) reports.push(response);
    else if (/^\/api\/videos\/[^/]+$/.test(path)) metadata.push(response);
  });

  // Hold the first report until the peer has removed the line on the server.
  let original, url, cleared;
  await page.route("**/api/videos/*/results", async (route) => {
    url = metadata[0].url();
    original = (await metadata[0].json()).calibration;
    assert.equal(original.finish.length, 2);
    cleared = await saveFromPeer(page, url, { ...original, finish: [] });
    await route.continue();
  }, { times: 1 });
  try {
    const first = page.waitForResponse("**/api/videos/*/results");
    await open.click();
    assertConflict(await first, metadata[0].headers()[version]);
    const frame = page.frameLocator("iframe");
    const place = button(frame, "Place the line");
    await place.waitFor();
    await frame.getByText("No complete laps", { exact: true }).waitFor();
    assert.equal(metadata.length, 2);
    assert.equal(reports.length, 2);
    assert.ok(cleared && cleared !== metadata[0].headers()[version]);
    assert.equal(metadata[1].headers()[version], cleared);
    assert.equal(reports[1].request().headers()[version], cleared);
    assert.equal(reports[1].headers()[version], cleared);
    assert.deepEqual((await reports[1].json()).calibration.finish, []);
    assert.deepEqual((await metadata[1].json()).calibration.finish, []);
    assert.deepEqual(writes, []);

    // The driver has no line to clear in the freshly opened editor.
    await place.click();
    const plane = page.locator('.of-plane[data-draw="true"]');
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
    assert.equal(metadata.length, 2);
    assert.equal(reports.length, 3);
    assert.deepEqual(writes, [new URL(finish).pathname]);
    assert.deepEqual((await (await page.request.get(url)).json()).calibration, original);
    original = null; // The peer has already restored the original fixture.
    console.log("Opening retried one changed setup. Remeasurement stopped without repeating an edit.");
  } finally {
    if (original) await saveFromPeer(page, url, original);
  }
}

export async function checkSetupDuringJob(page, origin) {
  const jobs = origin + "/api/jobs";
  const [session] = await (await page.request.get(origin + "/api/activities")).json();
  const [link] = session.runs[0].sources;
  const url = origin + "/api/videos/" + link.id;
  const original = (await (await page.request.get(url)).json()).calibration;
  const job = { id: "measuring", video_id: link.id, status: "running", progress: 0 };
  let done = false;
  await page.route(jobs, (r) => r.fulfill({ json: [job] }));
  await page.route(jobs + "/" + job.id, (r) =>
    r.fulfill({ json: done ? { ...job, status: "done" } : job }));

  // Finish the simulated job while the real finish-line save is in flight.
  const readings = [];
  page.on("response", (r) => {
    if (r.url() === url + "/results") readings.push(r);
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
    await button(page, "Remove finish line").click();
    const committed = await write;
    assert.ok(committed.ok());
    const current = committed.headers()[version];
    assert.ok(current && current !== readings[0].headers()[version]);
    await button(page.frameLocator("iframe"), "Place the line").waitFor();
    assert.ok(readings.length >= 2);
    for (const response of readings.slice(1)) {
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
    assert.equal(await page.locator("iframe").count(), 0);
    console.log("Job completion used the driver's new finish and rejected a peer setup change.");
  } finally {
    const final = (await (await page.request.get(url)).json()).calibration;
    if (!final.finish.length) await saveFromPeer(page, url, original);
  }
}
