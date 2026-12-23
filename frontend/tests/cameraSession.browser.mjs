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
      (path.includes("/runs/") &&
        path !== `/api/practice/${owner.id}/runs/${run.id}`)
    )
      unexpected.push([req.method(), path]);
  });
  let status = camera;
  await page.route(origin + "/api/live", (r) =>
    r.fulfill({ json: status }),
  );
  const retry = page.getByRole("button", { name: "Retry", exact: true });
  for (const mode of ["empty", "retry", "stop"]) {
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
      }
      if (mode === "stop") await pending.promise;
      await r.continue();
    });
    await Promise.all([page.waitForRequest(detail), page.goto(origin)]);
    if (mode === "stop") {
      // A stopped camera must release the UI even before its Session arrives.
      status = { state: "off" };
      await page.getByRole("heading", { name: other.name }).waitFor();
      await page
        .getByRole("button", { name: "New session", exact: true })
        .and(page.locator(":enabled"))
        .waitFor();
      pending.resolve();
    } else {
      if (mode === "retry") {
        // The second response is successful but belongs to another Session.
        for (let i = 1; i <= 2; i++) {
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
    assert.equal(reads, mode === "retry" ? 3 : 1);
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
  const pending = page.waitForRequest(stale);
  status = { ...waiting, activity_id: delayed };
  await pending;
  const aborted = page.waitForEvent("requestfailed", (r) => r.url() === stale);
  status = camera;
  await page.locator(".runSummary tbody tr").first().waitFor();
  held.resolve();
  await aborted;
  assert.equal(await page.getByRole("alert").count(), 0);
  assert.deepEqual(unexpected, []);
}
