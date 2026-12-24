import assert from "node:assert/strict";

export async function checkTimingFailure({
  page,
  home,
  button,
  field,
  run,
  camera,
  read,
  all,
  expectedFailures,
  expectMovingPreview,
  markOval,
}) {
  const live = "**/api/live";
  const stop = live + "/stop";
  const warning = home.getByRole("alert").filter({ hasText: /Timing stopped/ });
  const full = /Storage is full|存储空间已满/;
  const rows = home.locator(".runSummary tbody tr");
  await page.unroute(stop);
  let stops = 0;
  page.on("request", (request) => {
    if (new URL(request.url()).pathname === "/api/live/stop") stops++;
  });

  // A real failed close must release the input and refresh the parent's Run list.
  await button("Live run").click();
  await camera.selectOption({ label: "2 · Track camera" });
  await field("Run name").fill("Interrupted close");
  await button("Open camera").click();
  await expectMovingPreview();
  await markOval();
  await rows.first().waitFor();
  const url = new URL("/api/live/stop", page.url()).href;
  expectedFailures.push({ url, status: 503 });
  const response = page.waitForResponse(url);
  await button("End run").click();
  assert.equal((await response).headers()["x-timing-failed"], "1");
  await warning.waitFor();
  assert.doesNotMatch(await warning.innerText(), full);
  await rows.first().waitFor();
  assert.equal(await button("End run").count(), 0);
  assert.equal((await read("live")).state, "off");
  await button("Back to runs").click();
  const interrupted = button("Open run", run("Interrupted close"));
  await interrupted.and(page.locator(":focus")).waitFor();
  await interrupted.press("Enter");
  await rows.first().waitFor();
  await button("Back to runs").click();
  assert.equal(stops, 1);

  // Reuse a committed Run to exercise stale live metadata and a legacy phone.
  let current;
  let missFirstRead = false;
  await page.route(live, (route) => {
    if (missFirstRead) {
      missFirstRead = false;
      expectedFailures.push({ url: route.request().url(), status: 503 });
      return route.fulfill({ status: 503, json: { detail: "Unavailable" } });
    }
    return current ? route.fulfill({ json: current }) : route.continue();
  });
  await page.route(stop, (route) => {
    assert.deepEqual(route.request().postDataJSON(), { save: true });
    const terminal = current.timing_failed;
    const headers = terminal ? { "X-Timing-Failed": "1" } : {};
    if (terminal && !current.run_id)
      headers["X-Timing-Failure"] = "storage_full";
    current = undefined;
    missFirstRead = !terminal;
    expectedFailures.push({ url, status: 503 });
    return route.fulfill({
      status: 503,
      headers,
      json: { detail: "Unavailable" },
    });
  });
  for (const phone of [false, true]) {
    current = {
      ...all,
      timing_failed: true,
      // A desktop can learn the cause on GET, a phone only at close.
      timing_failure: phone ? undefined : "storage_full",
      photo_limit_reached: true,
      state: phone ? "waiting" : "live",
      device: phone ? null : all.device,
      run_id: phone ? undefined : all.run_id,
      error: "Camera disconnected. Retrying…",
      delay: 9,
    };
    await button("Live run").click();
    await warning.waitFor();
    assert.equal(full.test(await warning.innerText()), !phone);
    assert.equal(
      await home
        .locator(".livePicture, .liveConnect, .liveTools, .liveBoard")
        .count(),
      0,
    );
    assert.equal(
      await home
        .getByText(/Waiting for|Retrying|Photo limit reached|Camera setup/)
        .count(),
      0,
    );
    if (!phone) {
      await rows.first().waitFor();
      await button("Lap Analysis").click();
      await home.locator(".runLaps section button").first().waitFor();
    }
    await page.setViewportSize({ width: 360, height: 800 });
    await button("简体中文", page).click();
    const alert = home
      .getByRole("alert")
      .filter({ hasText: "最近的圈次可能未保存" });
    await alert.waitFor();
    assert.equal(full.test(await alert.innerText()), !phone);
    assert.ok(
      await home
        .locator(".liveCamera")
        .evaluate((el) => el.scrollWidth <= el.clientWidth),
    );
    await button(phone ? "关闭" : "结束出车").click();
    await home.getByRole("alert").filter({ hasText: "请先释放空间" }).waitFor();
    await button("返回出车记录").click();
    await button("English", page).click();
    await page.setViewportSize({ width: 1366, height: 768 });
    await button("Live run").waitFor();
  }
  assert.equal(stops, 3);

  // An unmarked failure does not establish whether timing was saved.
  current = { ...all, state: "waiting" };
  await button("Live run").click();
  await button("End run").click();
  await home.getByText(/Camera closed. Check the run data/).waitFor();
  assert.equal(await warning.count(), 0);
  assert.equal(await home.getByText(full).count(), 0);
  await button("Back to runs").click();
  await button("Live run").waitFor();
  assert.equal(stops, 4);
  assert.equal(missFirstRead, false);
  await page.unroute(stop);

  // A failed manual import leaves the only recording in the recovery folder.
  // Keep the location visible after the status probe reports an idle camera.
  const folder = "C:\\Studio\\" + "recording-".repeat(12) + "live";
  current = { ...all, state: "waiting", automatic: false, run_id: undefined, can_save: true };
  await page.route(stop, (route) => {
    assert.equal(route.request().headers()["x-rc-capture"], current.capture_id);
    current = undefined;
    expectedFailures.push({ url, status: 500 });
    return route.fulfill({ status: 500, json: { detail: "The received video is in " + folder } });
  }, { times: 1 });
  await button("Live run").click();
  await button("Stop and save run").click();
  await page.setViewportSize({ width: 360, height: 800 });
  const recovery = home.getByRole("alert").filter({ hasText: folder });
  await recovery.waitFor();
  assert.ok(await recovery.evaluate((el) => el.scrollWidth <= el.clientWidth));
  await button("Back to runs").click();
  await page.setViewportSize({ width: 1366, height: 768 });
  await button("Live run").waitFor();
  assert.equal(stops, 5);
  await page.unroute(live);
  console.log(
    "Timing failure, committed Run review, phone recovery and uncertain stop passed.",
  );
}
