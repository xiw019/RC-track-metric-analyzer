import assert from "node:assert/strict";

export async function checkActivityIndex(page, origin) {
  const list = origin + "/api/activities";
  const [owner] = await (await page.request.get(list)).json();
  const link = owner.runs[0].sources[0];
  const empty = { ...owner, id: "d".repeat(24), name: "Empty day", runs: [] };
  const slow = { ...empty, id: "c".repeat(24), name: "Waiting day" };
  const summary = ({ runs, ...meta }) => ({ ...meta, run_count: runs.length });
  const pick = (item) => page.locator(".sessionRail .actPick").filter({ hasText: item.name });
  const heading = (item) => page.getByRole("heading", { name: item.name, exact: true });
  const button = (name) => page.getByRole("button", { name, exact: true });
  const gate = Promise.withResolvers();
  const released = Promise.withResolvers();
  const reads = [];
  let lateJob = false;
  await page.route(list, (route) => {
    const headers = route.request().headers();
    const index = headers["x-rc-index"] === "1";
    const job = headers["x-rc-source"];
    reads.push(job || (index ? "index" : "all"));
    if (!index) return route.fulfill({ json: [owner, slow, empty] });
    if (lateJob && job !== link.id)
      return route.fulfill({ json: [empty, summary(owner)] });
    return route.fulfill({ json: [owner, summary(slow), summary(empty)] });
  });
  await page.route(list + "/" + slow.id, async (route) => {
    await gate.promise;
    await route.fulfill({ json: slow });
    released.resolve();
  });
  await page.route(list + "/" + empty.id, (route) => route.fulfill({ json: empty }));
  await page.goto(origin);
  await heading(owner).waitFor();
  await Promise.all([page.waitForRequest(list + "/" + slow.id), pick(slow).click()]);
  await page.getByText("Loading session…", { exact: true }).waitFor();
  assert.equal(await button("New run").count(), 0);
  assert.equal(await heading(owner).count(), 0);
  await pick(empty).click();
  await heading(empty).waitFor();
  gate.resolve();
  await released.promise;
  assert.equal(await heading(slow).count(), 0);
  assert.ok(await heading(empty).isVisible());
  assert.deepEqual(reads, ["index"]);
  await button("Track library").click();
  await button("Create track").waitFor();
  assert.deepEqual(reads, ["index", "all"]);

  // A queue that finishes loading after the index must find the real Session.
  await page.goto("about:blank");
  reads.length = 0;
  lateJob = true;
  const jobs = Promise.withResolvers();
  const job = { id: "queued", video_id: link.id, status: "running", progress: 0 };
  await page.route(origin + "/api/jobs", async (route) => {
    await jobs.promise;
    await route.fulfill({ json: [job] });
  });
  await page.route(origin + "/api/jobs/queued", (route) => route.fulfill({ json: job }));
  await page.goto(origin);
  await heading(empty).waitFor();
  const poll = page.waitForRequest(origin + "/api/jobs/queued");
  jobs.resolve();
  await poll;
  assert.deepEqual(reads, ["index", link.id]);
  assert.equal(await page.locator(".editorName").innerText(), owner.name + " / " + owner.runs[0].name);
}
