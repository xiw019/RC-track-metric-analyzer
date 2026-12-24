import assert from "node:assert/strict";

export async function checkTrackingReconnect(page, origin) {
  const [session] = await (await page.request.get(origin + "/api/activities")).json();
  const [link] = session.runs[0].sources;
  const jobs = origin + "/api/jobs";
  const status = jobs + "/reconnecting";
  const result = origin + "/api/videos/" + link.id + "/results";
  const job = { id: "reconnecting", video_id: link.id, status: "running", progress: 0.27 };
  const cancel = page.getByRole("button", { name: "Cancel", exact: true });
  const progress = page.getByRole("progressbar");
  const requests = [];
  let reads = 0;
  let polls = 0;
  page.on("request", (request) => {
    if (request.method() === "POST" || request.url().startsWith(jobs + "/"))
      requests.push(request.url());
    if (request.url() === result || request.url() === origin + "/api/videos/" + link.id + "/editor") reads++;
  });
  await page.route(jobs, (route) => route.fulfill({ json: [job] }));
  await page.route(status, (route) => {
    polls++;
    if (polls === 1) return route.fulfill({ status: 503 });
    if (polls === 2) return route.abort("connectionreset");
    return route.fulfill({ json: { ...job, status: "done" } });
  });
  await page.goto(origin);
  await page.getByText("Reconnecting to tracking…", { exact: true }).waitFor();
  assert.equal(await progress.getAttribute("aria-valuenow"), "27");
  assert.ok(await cancel.isEnabled());
  // The first read after completion fails. Retrying must never restart tracking.
  await page.route(result, (route) => route.fulfill({ status: 503 }), { times: 1 });
  await page.getByRole("button", { name: "Refresh report" }).click();
  await page.locator("[data-analysis-desk]").locator("#lap0_0").waitFor();
  assert.deepEqual(requests, [status, status, status]);
  assert.equal(reads, 3);

  // Cancellation lost its acknowledgement. Reconcile with the original job.
  requests.length = 0;
  reads = 0;
  let cancels = 0;
  await page.route(status, (route) => {
    if (!cancels) return route.fulfill({ status: 503 });
    return route.fulfill({ json: { ...job, status: cancels === 1 ? "running" : "cancelled" } });
  });
  await page.route(status + "/cancel", (route) => {
    if (++cancels === 1) return route.abort("connectionreset");
    return route.fulfill({ json: job });
  });
  // Simulate a completion that has already reached JSON decoding when we cancel.
  await page.addInitScript((url) => {
    const read = Response.prototype.json;
    let seenRunning = false;
    Response.prototype.json = async function () {
      const data = await read.call(this);
      if (this.url !== url || data.status !== "running") return data;
      if (seenRunning) {
        await new Promise((resolve) => { window.finishLate = resolve; });
        return { ...data, status: "done" };
      }
      seenRunning = true;
      return data;
    };
  }, status);
  await page.reload();
  await page.getByText("Reconnecting to tracking…", { exact: true }).waitFor();
  await page.getByRole("button", { name: "简体中文" }).click();
  await page.getByText("正在重新连接追踪任务…", { exact: true }).waitFor();
  await page.getByRole("button", { name: "English" }).click();
  await cancel.click();
  await page.getByText("Cancellation not confirmed. Try again.", { exact: true }).waitFor();
  await page.waitForFunction(() => !!window.finishLate);
  await cancel.click();
  await page.getByText("Canceled. Previous results were kept.", { exact: true }).waitFor();
  await page.evaluate(() => {
    window.finishLate();
    return new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  });
  assert.equal(await progress.count(), 0);
  assert.equal(reads, 1);
  assert.deepEqual(requests.filter((url) => url !== status), [status + "/cancel", status + "/cancel"]);
  console.log("Tracking retained the job across disconnects, report retry and cancellation.");
}
