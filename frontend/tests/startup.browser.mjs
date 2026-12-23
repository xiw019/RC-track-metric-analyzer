import assert from "node:assert/strict";

export async function checkStartup(page, origin) {
  const catalogue = origin + "/api/activities";
  const jobs = origin + "/api/jobs";
  const [session] = await (await page.request.get(catalogue)).json();
  const [run] = session.runs;
  const [link] = run.sources;
  const job = {
    id: "active",
    video_id: link.id,
    status: "running",
    progress: 0,
  };
  const orphan = { ...job, id: "old", video_id: link.asset_id };
  const open = page.getByRole("button", { name: "Open report", exact: true });
  const results = [];
  page.on("request", (request) => {
    if (request.url().endsWith("/results")) results.push(request.url());
  });
  await page.route(jobs + "/active", (r) => r.fulfill({ json: job }));

  for (const mode of ["orphan", "list first", "jobs first", "retry"]) {
    const listFirst = mode === "orphan" || mode === "list first";
    const queue = mode === "orphan" ? [orphan] : [orphan, job];
    const gate = Promise.withResolvers();
    let reads = 0;
    results.length = 0;
    await page.route(jobs, async (route) => {
      if (listFirst) await gate.promise;
      await route.fulfill({ json: queue });
    });
    await page.route(catalogue, async (route) => {
      const attempt = ++reads;
      if (!listFirst) await gate.promise;
      if (mode === "retry" && attempt === 1)
        return route.fulfill({ status: 503, json: { detail: "Unavailable" } });
      await route.continue();
    });

    if (listFirst) {
      await page.goto(origin);
      await open.waitFor();
      assert.ok(await open.isDisabled());
    } else {
      const [queued] = await Promise.all([
        page.waitForResponse(jobs),
        page.goto(origin),
      ]);
      await queued.finished();
    }
    let release = gate.resolve;
    if (mode === "retry") {
      gate.resolve();
      const reload = page.getByRole("button", { name: "Reload", exact: true });
      await reload.waitFor();
      assert.equal(reads, 1);
      assert.deepEqual(results, []);
      release = () => reload.click();
    }
    if (mode === "orphan") {
      release();
      await open.and(page.locator(":enabled")).waitFor();
      assert.deepEqual(results, []);
    } else {
      await Promise.all([page.waitForRequest(jobs + "/active"), release()]);
      assert.equal(
        await page.locator(".editorName").innerText(),
        session.name + " / " + run.name,
      );
      assert.deepEqual(results, [
        origin + "/api/videos/" + link.id + "/results",
      ]);
    }
    assert.equal(reads, mode === "retry" ? 2 : 1, mode);
    await page.unroute(jobs);
    await page.unroute(catalogue);
  }

  // The camera may have started after the server listed an active job.
  // Rejoining it cancels recovery even when a recording is already loading.
  const live = origin + "/api/live";
  const video = origin + "/api/videos/" + link.id;
  const camera = Promise.withResolvers();
  const metadata = Promise.withResolvers();
  await page.route(jobs, (r) => r.fulfill({ json: [job] }));
  await page.route(live + "/devices", (r) =>
    r.fulfill({ json: { devices: [] } }),
  );
  await page.route(
    live,
    async (route) => {
      await camera.promise;
      await route.fulfill({ json: { state: "live", activity_id: session.id } });
    },
    { times: 1 },
  );
  await page.route(video, async (route) => {
    await metadata.promise;
    await route.continue();
  });
  results.length = 0;
  const cancelled = page.waitForEvent(
    "requestfailed",
    (r) => r.url() === video,
  );
  await Promise.all([page.waitForRequest(video), page.goto(origin)]);
  camera.resolve();
  await page.locator("#timingMode").waitFor();
  metadata.resolve();
  await cancelled;
  assert.deepEqual(results, []);
  assert.equal(await page.locator(".editorName, [role=alert]").count(), 0);
}

// A library error can expose Reload after the first Session list succeeded.
export async function checkStartupReload(page, origin) {
  const url = origin + "/api/activities";
  const [session] = await (await page.request.get(url)).json();
  const link = session.runs[0].sources[0];
  const job = { id: "old", video_id: link.id, status: "running", progress: 0 };
  const jobs = Promise.withResolvers();
  const refreshed = Promise.withResolvers();
  const opened = [];
  let reads = 0;
  page.on("request", (r) => {
    if (r.url().startsWith(origin + "/api/videos/")) opened.push(r.url());
  });
  await page.route("**/api/jobs", async (r) => {
    await jobs.promise;
    await r.fulfill({ json: [job] });
  });
  await page.route(url, async (r) => {
    if (++reads === 1) return r.continue();
    await refreshed.promise;
    await r.fulfill({ json: [] });
  });
  const first = page.waitForResponse(url);
  await page.route(
    "**/api/events",
    async (r) => {
      await (await first).finished();
      await r.fulfill({ status: 503, json: { detail: "Busy" } });
    },
    { times: 1 },
  );
  await page.goto(origin);
  await Promise.all([
    page.waitForRequest(url),
    page.getByRole("button", { name: "Reload", exact: true }).click(),
  ]);
  jobs.resolve();
  // Settings unlocks once Studio has processed the queue.
  await page
    .getByRole("button", { name: "Settings", exact: true })
    .and(page.locator(":enabled"))
    .waitFor();
  refreshed.resolve();
  assert.deepEqual(opened, []);
  await page
    .getByRole("heading", { name: "Start your first session" })
    .waitFor();
  await page
    .getByRole("button", { name: "New session", exact: true })
    .and(page.locator(":enabled"))
    .waitFor();
  assert.equal(reads, 2);
  assert.deepEqual(opened, []);
}
