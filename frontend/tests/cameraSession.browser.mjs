import assert from "node:assert/strict";

export async function checkCameraSession(page, origin) {
  const list = origin + "/api/activities";
  const sessions = await (await page.request.get(list)).json();
  const owner = sessions.find((s) => s.runs.some((r) => r.timing));
  const run = owner.runs.find((r) => r.timing);
  const other = {
    ...owner,
    id: "d".repeat(24),
    name: "Earlier visit",
    runs: [],
  };
  const detail = list + "/" + owner.id;
  const camera = {
    state: "waiting",
    capture_id: "1".repeat(24),
    activity_id: owner.id,
    run_id: run.id,
    run_name: run.name,
    automatic: true,
    storage: "data",
    scope: "all",
    tracking: true,
    device: "Track camera",
    cars: [],
    area: [],
    finish: [],
    addresses: [],
  };
  const unexpected = [];
  page.on("request", (req) => {
    const path = new URL(req.url()).pathname;
    if (
      req.method() !== "GET" ||
      path === "/api/live/devices" ||
      path.includes("/videos/") ||
      (path.includes("/runs/") &&
        path !== `/api/practice/${owner.id}/runs/${run.id}`)
    )
      unexpected.push([req.method(), path]);
  });
  let status = camera;
  const live = origin + "/api/live";
  let probes = 0;
  let pause = false;
  await page.route(live, async (r) => {
    probes++;
    if (pause) {
      // Freeze before the response schedules its next poll, after lazy startup.
      pause = false;
      const now = await page.evaluate(() => Date.now());
      await page.clock.pauseAt(new Date(now + 1000));
    }
    return r.fulfill({ json: status });
  });
  async function nextProbe(delay, count) {
    await page.clock.runFor(delay - 1);
    assert.equal(probes, count, "early camera status request");
    await Promise.all([
      page.waitForResponse(live).then((r) => r.finished()),
      page.clock.runFor(1),
    ]);
  }
  const button = (name) => page.getByRole("button", { name, exact: true });
  const retry = button("Retry");
  const timing = page.locator(`[data-run-id="${run.id}"] [data-run-timing]`);
  async function stopAndReturn(end) {
    await page.route(live + "/stop", (r) => {
      assert.equal(r.request().headers()["x-rc-capture"], camera.capture_id);
      status = { state: "off" };
      return r.fulfill({ json: { session: owner } });
    }, { times: 1 });
    // A click can return before the stop request reaches the route.
    const stopped = page.waitForResponse(live + "/stop");
    await end.click();
    assert.equal((await stopped).status(), 200);
    await button("Back to runs").click();
  }

  // A late camera can take over after the driver has left the Sessions tab.
  const discovery = Promise.withResolvers();
  await page.route(list, (r) => r.fulfill({ json: [other, owner] }));
  await page.route(
    live,
    async (r) => {
      await discovery.promise;
      await r.fallback();
    },
    { times: 1 },
  );
  await Promise.all([page.waitForRequest(live), page.goto(origin)]);
  await page.getByRole("heading", { name: other.name, exact: true }).waitFor();
  await button("Track library").click();
  assert.equal(
    await button("Track library").getAttribute("aria-pressed"),
    "true",
  );
  discovery.resolve();
  await page.locator(".runSummary tbody tr").first().waitFor();
  await stopAndReturn(button("End run"));
  await button("Sessions").and(page.locator(":enabled")).waitFor();
  assert.equal(await button("Sessions").getAttribute("aria-pressed"), "true");
  await page.getByRole("heading", { name: owner.name, exact: true }).waitFor();
  await timing.and(page.locator(":focus")).waitFor();
  await page.keyboard.press("Enter");
  await page.locator(".runSummary tbody tr").first().waitFor();
  assert.equal(await page.locator(".runResultChoice").count(), 0, "A single Live clock needs no picker");
  assert.deepEqual(unexpected.splice(0), [
    ["POST", "/api/live/stop"],
    ["GET", `/api/activities/${owner.id}/runs/${run.id}/results`],
  ]);
  await page.goto("about:blank");
  await page.unroute(list);
  status = camera;

  // A failed library must not mask the catalogue failure that blocks Live.
  const catalogue = Promise.withResolvers();
  await page.route(
    origin + "/api/events",
    (r) => r.fulfill({ status: 503, json: { detail: "Events offline" } }),
    { times: 1 },
  );
  await page.route(
    list,
    async (r) => {
      await catalogue.promise;
      await r.fulfill({ status: 503, json: { detail: "Sessions offline" } });
    },
    { times: 1 },
  );
  await page.goto(origin);
  await page.getByText("Events offline", { exact: true }).waitFor();
  catalogue.resolve();
  await page.getByText("Sessions offline", { exact: true }).waitFor();
  assert.ok(await button("Sessions").isDisabled());
  await button("Reload").press("Enter");
  await page.locator(".runSummary tbody tr").first().waitFor();
  assert.deepEqual(unexpected, []);
  await page.goto("about:blank");

  // The timed Run must remain usable as secondary libraries settle.
  for (const library of ["events", "track-library"]) {
    const url = origin + "/api/" + library;
    const fail = library === "track-library";
    const held = Promise.withResolvers();
    status = camera;
    await page.route(list, (r) => r.fulfill({ json: [other, owner] }));
    if (fail)
      await page.route(list, (r) => r.fulfill({ json: [other] }), { times: 1 });
    await page.route(url, async (r) => {
      await held.promise;
      if (fail)
        return r.fulfill({ status: 503, json: { detail: "Tracks offline" } });
      await r.continue();
    });
    await Promise.all([page.waitForRequest(url), page.goto(origin)]);
    await page.locator(".runSummary tbody tr").first().waitFor();
    const end = await button("End run").elementHandle();
    assert.ok(await button("Sessions").isDisabled());
    assert.equal(await page.locator(".actStatus").count(), 0);
    const settled = page.waitForResponse(url);
    held.resolve();
    await (await settled).finished();
    await page.unroute(url);
    await page.waitForResponse(live);
    assert.ok(await end.evaluate((el) => el.isConnected));
    assert.equal(await page.locator(".actStatus, [role=alert]").count(), 0);
    assert.ok(await button("Track library").isDisabled());
    await stopAndReturn(end);
    if (fail) {
      await page
        .getByRole("alert")
        .filter({ hasText: "Tracks offline" })
        .waitFor();
      assert.ok(await button("Sessions").isDisabled());
      await button("Reload").click();
    }
    await page
      .getByRole("heading", { name: owner.name, exact: true })
      .waitFor();
    await timing.and(page.locator(":focus")).waitFor();
    assert.ok(await button("Sessions").isEnabled());
    assert.deepEqual(unexpected.splice(0), [["POST", "/api/live/stop"]]);
    await page.goto("about:blank");
    await page.unroute(list);
  }
  for (const mode of ["empty", "retry", "late", "stop"]) {
    status = camera;
    const stopping = mode === "stop" || mode === "late";
    let reads = 0;
    const pending = Promise.withResolvers();
    await page.route(list, (r) =>
      r.fulfill({ json: mode === "empty" ? [] : [other] }),
    );
    await page.route(detail, async (r) => {
      reads++;
      if (mode === "retry") {
        if (reads === 1)
          return r.fulfill({ status: 503, json: { detail: "Unavailable" } });
        if (reads === 2) return r.fulfill({ json: other });
        if (reads === 3) return r.fulfill({ json: { ...owner, runs: undefined } });
      }
      if (stopping) await pending.promise;
      await r.continue();
    });
    if (mode === "stop") {
      await page.clock.install();
      pause = true;
      probes = 0;
    }
    await Promise.all([page.waitForRequest(detail), page.goto(origin)]);
    if (stopping) {
      if (mode === "stop") await nextProbe(1000, 1);
      status = { state: "off" };
      // The detail can return before the next poll observes the stop.
      if (mode === "late") pending.resolve();
      else await nextProbe(1000, 2);
      await page.getByRole("heading", { name: other.name }).waitFor();
      await page
        .getByRole("button", { name: "New session", exact: true })
        .and(page.locator(":enabled"))
        .waitFor();
      if (mode === "stop") {
        pending.resolve();
        await page.clock.resume();
      }
    } else {
      if (mode === "retry") {
        // Reject another Session and a summary without Run details.
        for (let i = 1; i <= 3; i++) {
          await page.getByRole("alert").waitFor();
          assert.equal(reads, i);
          await Promise.all([
            page.waitForResponse(detail),
            retry.press("Enter"),
          ]);
        }
      }
      await page.locator(".runSummary tbody tr").first().waitFor();
      assert.equal(await page.getByRole("alert").count(), 0);
    }
    assert.equal(reads, mode === "retry" ? 4 : 1);
    await page.goto("about:blank");
    await page.unroute(list);
    await page.unroute(detail);
  }

  // A mounted camera changes Sessions twice while the intermediate read is slow.
  const delayed = "e".repeat(24);
  const stale = list + "/" + delayed;
  const held = Promise.withResolvers();
  const waiting = { ...camera, run_id: undefined, tracking: false };
  status = { ...waiting, activity_id: other.id, device: "Earlier camera" };
  await page.route(list, (r) => r.fulfill({ json: [other] }));
  await page.route(stale, async (r) => {
    await held.promise;
    await r.fulfill({ json: { ...other, id: delayed } });
  });
  await page.goto(origin);
  await page.getByText("Earlier camera", { exact: true }).waitFor();
  pause = true;
  status = { ...status, device: "Ready" };
  await page.getByText("Ready", { exact: true }).waitFor();
  const pending = page.waitForRequest(stale);
  status = { ...waiting, activity_id: delayed };
  await nextProbe(200, probes);
  await pending;
  const aborted = page.waitForEvent("requestfailed", (r) => r.url() === stale);
  status = camera;
  await nextProbe(1000, probes);
  await page.locator(".runSummary tbody tr").first().waitFor();
  held.resolve();
  await aborted;
  assert.equal(await page.getByRole("alert").count(), 0);
  assert.deepEqual(unexpected, []);
}
