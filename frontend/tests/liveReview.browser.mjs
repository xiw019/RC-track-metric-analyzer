import assert from "node:assert/strict";

// Rejoin a simulated automatic camera over the real dashboard journal and MP4s.
export async function checkLiveReview({ page, home, button }) {
  const review = home.locator(".liveReview");
  const rows = review.locator(".reviewLaps button");
  const player = review.locator(".lapVideo");
  const history = "**/api/practice/*/laps*";
  const key = "a".repeat(24);
  let status = {
    state: "live",
    capture_id: "2".repeat(24),
    automatic: true,
    activity_id: key,
    tracking: true,
    seconds: 15,
    cars: [],
    recordings: 0,
    width: 320,
    height: 180,
    behind: 0,
    area: [
      [0, 0],
      [320, 0],
      [320, 180],
    ],
    finish: [
      [160, 0],
      [160, 90],
    ],
    device: "Test camera",
    storage: "continuous",
    error: "",
  };
  await page.route("**/api/live", (route) => route.fulfill({ json: status }));
  let fail = true;
  await page.route(history, (route) => {
    const url = new URL(route.request().url());
    if (fail && url.searchParams.has("before")) {
      fail = false;
      return route.fulfill({ status: 503, json: { detail: "Busy" } });
    }
    url.searchParams.set("limit", "2");
    return route.continue({ url: url.href });
  });
  await button("Live run").click();
  await button("Timing board").press("Enter");
  await button("Session laps").press("Enter");
  await rows.nth(1).waitFor();
  assert.equal(await rows.count(), 2);
  const first = await rows.allTextContents();
  await button("Older laps").click();
  await review.getByRole("alert").waitFor();
  assert.deepEqual(await rows.allTextContents(), first);
  await button("Retry", review).click();
  await rows.last().filter({ hasText: "3.000" }).waitFor();
  assert.ok(await button("Older laps").isDisabled());
  await button("Newer laps").click();
  await rows.first().filter({ hasText: "1.000" }).waitFor();
  assert.deepEqual(await rows.allTextContents(), first);
  await button("Older laps").click();
  await rows.last().filter({ hasText: "3.000" }).waitFor();

  const media = "**/api/practice/*/runs/*/laps/*/*/video/*";
  let release;
  const blocked = new Promise((resolve) => {
    release = resolve;
  });
  await page.route(
    media,
    async (route) => {
      await blocked;
      await route.continue();
    },
    { times: 1 },
  );
  const pending = page.waitForRequest(media);
  await rows.last().press("Enter");
  const old = await pending;
  try {
    assert.ok(old.headers().range);
    assert.ok(
      await button("Close video", review).evaluate(
        (el) => document.activeElement === el,
      ),
    );
    assert.ok(await button("End automatic timing").isEnabled());
    status = { ...status, seconds: 42 };
    await home.locator(".liveBar time").getByText("42").waitFor();
    const cancelled = page.waitForEvent("requestfailed", (r) => r === old);
    await rows.first().click();
    await cancelled;
    await player.getByText(/Only part of this lap/).waitFor();
  } finally {
    release();
  }
  await rows.last().press("Enter");
  await player.getByRole("slider").waitFor();
  await page.setViewportSize({ width: 360, height: 800 });
  await button("简体中文").click();
  await button("返回计时大屏").waitFor();
  await button("结束自动计时").waitFor();
  for (const el of [home.locator(".liveCamera"), review, player])
    assert.ok(await el.evaluate((e) => e.scrollWidth <= e.clientWidth));
  await button("关闭录像").press("Escape");
  await player.waitFor({ state: "detached" });
  assert.ok(await rows.last().evaluate((el) => document.activeElement === el));
  await page.keyboard.press("Escape");
  await home.locator(".timingBoard").waitFor();
  assert.ok(
    await button("场次圈次").evaluate((el) => document.activeElement === el),
  );
  await button("English").click();
  await button("Session laps").click();
  await rows.first().waitFor();
  status = { ...status, timing_failed: true, timing_failure: "storage_full" };
  await review.waitFor({ state: "detached" });
  await home
    .getByRole("alert")
    .filter({ hasText: /Storage is full/ })
    .waitFor();
  console.log(
    "Read-only review, independent paging, media cancellation and timing failure passed.",
  );
}

// Real capture worker and committed laps, with just the refresh request held.
export async function stopDuringReview({ page, home, button, all }) {
  await button("Session laps").click();
  const review = home.locator(".liveReview");
  await review.locator(".reviewLaps button").nth(1).waitFor();
  assert.equal(await home.locator(".runLegend").count(), 0);
  assert.ok((await review.innerText()).includes("Afternoon"));
  const history = "**/api/practice/" + all.activity_id + "/laps";
  const held = Promise.withResolvers();
  await page.route(history, (route) => held.resolve(route), { times: 1 });
  await button("Latest laps").click();
  const route = await held.promise;
  try {
    await review.getByText("Loading laps…").waitFor();
    const next = await page.waitForResponse("**/api/live");
    assert.equal((await next.json()).run_id, all.run_id);
    const cancelled = page.waitForEvent("requestfailed", (r) => r === route.request());
    await button("End run").click();
    await button("Back to runs").waitFor();
    await cancelled;
    assert.equal(await review.count(), 0);
  } finally {
    await route.continue();
  }
}
