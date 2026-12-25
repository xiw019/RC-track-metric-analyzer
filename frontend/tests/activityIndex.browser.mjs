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
    assert.equal(headers["x-rc-source"], undefined);
    reads.push(index ? "index" : "all");
    if (!index) return route.fulfill({ json: [owner, slow, empty] });
    if (lateJob)
      return route.fulfill({ json: [empty, summary(owner)] });
    return route.fulfill({ json: [owner, summary(slow), summary(empty)] });
  });
  await page.route(list + "/" + slow.id, async (route) => {
    await gate.promise;
    await route.fulfill({ json: slow });
    released.resolve();
  });
  await page.route(list + "/" + empty.id, (route) => route.fulfill({ json: empty }));
  await page.route(origin + "/api/activities/" + empty.id + "/vehicles/summary",
    (route) => route.fulfill({ json: { cars: 0, stints: 0 } }));
  const library = origin + "/api/track-library";
  const first = { id: "one", name: "New course", layouts: [] };
  const oval = { id: "two", name: "Club oval", layouts: [{ id: "l", name: "Indoor", revisions: [] }] };
  let writes = 0;
  await page.route(library, (route) => {
    if (route.request().method() === "GET") return route.fulfill({ json: [first, oval] });
    if (!writes++) return route.fulfill({ status: 503, json: { detail: "Track not saved" } });
    return route.fulfill({ json: { ...first, id: "three", name: route.request().postDataJSON().name } });
  });
  let references = 0;
  await page.route(library + "/sources", (route) => {
    if (!references++) return route.fulfill({ status: 503, json: { detail: "Sources unavailable" } });
    return route.fulfill({ json: [{ id: link.id, session: "Thursday", run: "Warmup", name: "12345678_A.mov" }] });
  });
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
  await heading(first).waitFor();
  assert.equal(references, 0);
  await page.locator(".actPick").filter({ hasText: oval.name }).click();
  await page.getByText("Sources unavailable", { exact: true }).waitFor();
  await button("Draw map").click();
  const x = page.getByLabel("X (m)", { exact: true });
  await x.fill("1");
  await button("Retry").click();
  await page.getByText("Sources unavailable", { exact: true }).waitFor({ state: "hidden" });

  assert.ok(await x.evaluate((el) => el.closest(".actMain") === document.activeElement));

  // A failed creation must keep the selected track and its in-progress drawing.
  const name = page.getByLabel("Track name", { exact: true });
  await name.fill("Summer");
  await button("Create track").click();
  await page.getByText("Track not saved", { exact: true }).waitFor();
  assert.equal(await name.inputValue(), "Summer");
  assert.ok(await heading(oval).isVisible());
  assert.equal(await x.inputValue(), "1");
  await button("Cancel").click();
  const picker = page.getByRole("combobox", { name: "Reference run", exact: true });
  await picker.selectOption(link.id);
  assert.equal(await picker.locator("option:checked").textContent(), "Thursday / Warmup / A.mov");
  assert.equal(references, 2);
  await button("Create track").click();
  await heading({ name: "Summer" }).waitFor();
  assert.equal(await name.inputValue(), "");
  assert.deepEqual(reads, ["index"]);

  // A queue that finishes loading after the index must find the real Session.
  await page.goto("about:blank");
  reads.length = 0;
  lateJob = true;
  let removed = false;
  const jobs = Promise.withResolvers();
  await page.route(list + "/" + owner.id, (route) => {
    reads.push(owner.id);
    if (removed) return route.fulfill({ status: 404, json: { detail: "Session not found." } });
    return route.fulfill({ json: owner });
  });
  const job = { id: "queued", session_id: owner.id, run_id: owner.runs[0].id, video_id: link.id, status: "running", progress: 0 };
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
  assert.deepEqual(reads, ["index", owner.id]);
  assert.equal(await page.locator(".editorName").innerText(), owner.name + " / " + owner.runs[0].name);

  // A job whose Session was deleted after listing must release navigation.
  removed = true;
  reads.length = 0;
  await page.reload();
  await heading(empty).waitFor();
  await button("New run").and(page.locator(":enabled")).waitFor();
  assert.deepEqual(reads, ["index", owner.id]);
  assert.equal(await pick(owner).count(), 0);
  assert.equal(await page.locator(".editorName, [role=alert]").count(), 0);
}
