import assert from "node:assert/strict";

export async function checkStartup(page, origin) {
  const catalogue = origin + "/api/activities";
  const jobs = origin + "/api/jobs";
  const [session] = await (await page.request.get(catalogue)).json();
  const [run] = session.runs;
  const [link] = run.sources;
  const job = {
    id: "active",
    session_id: session.id, run_id: run.id,
    video_id: link.id,
    status: "running",
    progress: 0,
  };
  const orphan = { ...job, id: "old", video_id: link.asset_id };
  const open = page.getByRole("button", { name: "Open run", exact: true });
  const video = origin + "/api/videos/" + link.id;
  const editor = video + "/editor";
  const results = [];
  page.on("request", (request) => {
    if ([video, editor, video + "/results"].includes(request.url())) results.push(request.url());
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
      assert.deepEqual(results, [editor]);
    }
    assert.equal(reads, mode === "retry" ? 2 : 1, mode);
    await page.unroute(jobs);
    await page.unroute(catalogue);
  }

  // A late camera takes precedence over both job recovery and manual opens.
  const live = origin + "/api/live";
  await page.route(live + "/devices", (r) =>
    r.fulfill({ json: { devices: [] } }),
  );
  for (const mode of ["job", "manual request", "manual response"]) {
    const camera = Promise.withResolvers();
    const recording = Promise.withResolvers();
    const entered = Promise.withResolvers();
    await page.route(jobs, (r) =>
      r.fulfill({ json: mode === "job" ? [job] : [] }),
    );
    await page.route(
      live,
      async (route) => {
        await camera.promise;
        await route.fulfill({ json: { state: "live", activity_id: session.id } });
      },
      { times: 1 },
    );
    await page.route(editor, async (route) => {
      const response = mode === "manual response" ? await route.fetch() : undefined;
      entered.resolve();
      await recording.promise;
      if (response) await route.fulfill({ response });
      else await route.continue();
    }, { times: 1 });
    results.length = 0;
    const cancelled = page.waitForEvent("requestfailed", (r) => r.url() === editor);
    await page.goto(origin);
    if (mode !== "job") await open.click();
    await entered.promise;
    camera.resolve();
    await page.locator("#timingMode").waitFor();
    recording.resolve();
    await cancelled;
    assert.deepEqual(results, [editor], mode);
    assert.equal(await page.locator(".editorName, [role=alert]").count(), 0);
    await page.unroute(jobs);
  }

  // Only completion of the recovered job for this exact link can refresh its report.
  const polls = [], writes = [];
  page.on("request", (r) => {
    if (r.url().startsWith(jobs + "/")) polls.push(r.url());
    if (r.method() !== "GET") writes.push(r.url());
  });
  await page.route(jobs, (r) => r.fulfill({ json: [job] }));
  await page.clock.install();
  const done = { ...job, status: "done" };
  for (const update of [{ ...job, id: "other" }, { ...done, video_id: link.asset_id }, done]) {
    polls.length = results.length = 0;
    await page.route(jobs + "/*", (r) => r.fulfill({ json: update }), { times: 1 });
    await page.goto(origin);
    if (update === done) {
      // The finish-line exercise can leave this recording with zero completed laps.
      await page.locator("[data-analysis-desk]").getByRole("button", { name: "Back to runs", exact: true }).waitFor();
      assert.equal(await page.locator(".editorName").innerText(), session.name + " / " + run.name);
      assert.deepEqual(results, [editor, video + "/results"]);
    } else {
      await page.getByText("Tracking status does not match this Run source.", { exact: true }).waitFor();
      await page.clock.fastForward(1000);
      assert.deepEqual(results, [editor]);
    }
    assert.deepEqual(polls, [jobs + "/active"]);
    assert.deepEqual(writes, []);
  }

  // The job succeeded. A foreign Run response must only retry the report,
  // even if there was no previous analysis to display.
  for (const tracked of [false, true]) {
    polls.length = results.length = 0;
    await page.route(jobs + "/*", (r) => r.fulfill({ json: done }), { times: 1 });
    if (!tracked) await page.route(editor, async (r) => {
      const response = await r.fetch();
      const { video } = await response.json();
      await r.fulfill({ response, headers: { ...response.headers(), "x-rc-tracks": "none" },
        json: { video: { ...video, tracked: false }, result: null } });
    }, { times: 1 });
    await page.route(video + "/results", async (r) => {
      const response = await r.fetch();
      assert.equal(response.headers()["x-rc-run"], run.id);
      await r.fulfill({ response, headers: { ...response.headers(), "x-rc-run": "other" } });
    }, { times: 1 });
    await page.goto(origin);
    await page.getByText("Tracking finished. The report could not be opened.").waitFor();
    assert.equal(await page.locator("[data-analysis-desk]").count(), 0);
    await page.getByRole("button", { name: "Refresh report" }).click();
    await page.locator("[data-analysis-desk]").getByRole("button", { name: "Back to runs" }).waitFor();
    assert.deepEqual(results, [editor, video + "/results", video + "/results"]);
    assert.deepEqual(polls, [jobs + "/active"]);
    assert.deepEqual(writes, []);
  }
}

// A library error can expose Reload after the first Session list succeeded.
export async function checkStartupReload(page, origin) {
  const url = origin + "/api/activities";
  const [session] = await (await page.request.get(url)).json();
  const link = session.runs[0].sources[0];
  const job = { id: "old", session_id: session.id, run_id: session.runs[0].id, video_id: link.id, status: "running", progress: 0 };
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
