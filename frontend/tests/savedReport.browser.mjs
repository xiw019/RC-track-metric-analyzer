import assert from "node:assert/strict";

export async function checkSavedReport(page, origin) {
  const list = origin + "/api/activities";
  const [session] = await (await page.request.get(list)).json();
  const [run] = session.runs;
  const [link] = run.sources;
  const url = list + `/${session.id}/runs/${run.id}/metrics?source=${link.id}`;
  // The fixture keeps its video for the editor exercises. Only change discovery.
  link.available = false;
  await page.route(list, (route) => route.fulfill({ json: [session] }));
  await page.route(list + "/" + session.id, (route) => route.fulfill({ json: session }));
  const forbidden = [], traces = [];
  page.on("request", (r) => {
    const path = new URL(r.url()).pathname;
    if (path.includes("/sources/") && path.includes("/laps/")) traces.push(path);
    if (path.endsWith("/report")) forbidden.push(path);
    if (r.method() !== "GET" || /^\/api\/(videos\/|practice\/[^/]+\/runs\/|live\/)/.test(path))
      forbidden.push(path);
  });
  const button = (name) => page.getByRole("button", { name, exact: true });
  const saved = page.locator(`button[data-link-id="${link.id}"]`);
  const back = page.locator(".backToRuns");
  await page.goto(origin);
  assert.equal(await saved.innerText(), "Open run");
  await page.getByText("Saved report", { exact: true }).waitFor();
  await saved.press("Enter");
  const row = page.locator(".runSummary tbody tr");
  await row.waitFor();
  assert.ok(await back.evaluate((el) => el === document.activeElement));
  const [name, laps, last, best] = await row.locator("td").allInnerTexts();
  assert.equal(name, "Amber");
  assert.equal(laps, "2");
  assert.ok(Math.abs(Number(last) - 8.75) < 0.01);
  assert.ok(Math.abs(Number(best) - 8) < 0.01);
  assert.deepEqual(traces, []);
  await button("Amber").click();
  await page.locator(".runLaps .lapBlock button").first().click();
  for (const selector of [".runPath", '[aria-label="Speed by distance"]', '[aria-label="Time gap by distance"]'])
    await page.locator(selector + " path").nth(1).waitFor();
  assert.equal(new Set(traces).size, 2);
  assert.equal(await page.locator("video, iframe, [data-analysis-desk]").count(), 0);
  await back.press("Enter");
  await page.locator("[data-link-id]:focus").waitFor();

  // A peer cleared the finish, then disconnected before the editor could remeasure.
  const editor = origin + "/api/videos/" + link.id;
  const current = await page.request.get(editor);
  const original = (await current.json()).calibration;
  const update = (response, data) => page.request.put(editor + "/calibration", {
    headers: { "x-rc-setup": response.headers()["x-rc-setup"] }, data,
  });
  await saved.press("Enter");
  await button("Amber").waitFor();
  const clear = await update(current, { ...original, finish: [] });
  assert.ok(clear.ok());
  try {
    await button("Amber").click();
    await page.getByRole("alert").getByText(/Calibration changed/).waitFor();
    await button("Reload").click();
    // Without a line from the driver the laps come from the default line. One lap fits it.
    await row.locator("td").nth(1).getByText("1", { exact: true }).waitFor();
    const [car, count, last] = await row.locator("td").allInnerTexts();
    assert.deepEqual([car, count], ["Amber", "1"]);
    assert.ok(Number(last) > 8.01 && Number(last) < 8.74, "Old lap times survived a finish clear");
    assert.equal(await page.getByText("No finish line is set. Lap times are unavailable.").count(), 0);
    await page.getByText("Finish line chosen automatically at the entry of the longest straight.").waitFor();
    await back.press("Enter");
    await saved.and(page.locator(":focus")).waitFor();
  } finally {
    const restore = await update(clear, original);
    assert.ok(restore.ok());
    assert.deepEqual(await restore.json(), original);
  }

  // The source is still tracked, but its sibling has no saved measurements.
  run.sources.unshift({ ...link, id: link.asset_id, tracked: false });
  await page.setViewportSize({ width: 720, height: 800 });
  await page.reload();
  assert.ok(await page.locator(`[data-link-id="${link.asset_id}"]`).isDisabled());
  await page.route(url, async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    json.run_id = "wrong";
    await route.fulfill({ response, json });
  }, { times: 1 });
  await saved.press("Enter");
  await page.getByText("The saved report does not match this Run source.").waitFor();
  assert.equal(await row.count(), 0);
  await button("Retry").press("Enter");
  await row.waitFor();
  await button("简体中文").click();
  await page.getByText("原始录像不可用。已保存的测量数据只供查看。").waitFor();
  assert.ok(await page.locator(".runWorkbench").evaluate((el) => el.scrollWidth <= el.clientWidth));
  await back.press("Enter");
  await saved.and(page.locator(":focus")).waitFor();

  // Reconnecting the original after a failed read should expose the editor
  // without discarding the current Session or requiring a page reload.
  await page.route(url, (route) => route.fulfill({
    status: 409,
    json: { detail: "Reconnect the original video and open its report to prepare offline analysis." },
  }), { times: 1 });
  await saved.press("Enter");
  await page.getByText("请重新连接原视频并打开报告，以便离线分析。").waitFor();
  link.available = true;
  await back.press("Enter");
  await button("打开报告").and(page.locator(":focus")).waitFor();
  assert.deepEqual(forbidden, []);
}
