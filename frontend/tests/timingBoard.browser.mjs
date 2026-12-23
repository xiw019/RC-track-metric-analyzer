import assert from "node:assert/strict";

export async function checkTimingBoard({
  page,
  home,
  button,
  read,
  failProbe,
}) {
  const viewport = page.viewportSize();
  const toggle = button("Timing board");
  const board = home.locator(".timingBoard");
  const identifying = home.locator(".liveState .liveIdentifying");
  const picture = home.locator(".livePicture canvas");
  await toggle.press("Enter");
  await board.locator("article").first().waitFor();
  await board.getByText(/^\d\d:\d\d:\d\d$/).waitFor();
  assert.equal(await picture.count(), 0);
  assert.equal(await home.locator(".runSummary").count(), 0);
  const live = await read("live");
  assert.ok(live.timing_health.saved_at > 0);
  assert.ok(Number.isInteger(live.timing_health.free_bytes));
  assert.ok(live.timing_health.free_bytes >= 0);

  // Exercise statuses too brief or unsafe to trigger on the real fixture.
  let status = {
    ...live,
    processed_fps: 8,
    delay: 2,
    identifying: 2,
    cars: [
      {
        id: 5,
        name: "Car 5",
        count: 23,
        review: true,
        position: null,
        laps: [{ number: 23, time: 6.123, estimated: true }],
        best: 5.918,
        current: null,
      },
    ],
    timing_health: {
      saved_at: null,
      free_bytes: 0,
      exits: [
        { id: 2, count: 12 },
        { id: 2, count: 7, review: true },
      ],
    },
  };
  const path = "**/api/live";
  await page.route(path, (route) =>
    status ? route.fulfill({ json: status }) : failProbe(route),
  );
  await home.getByText("Camera frames delayed").waitFor();
  await board.getByText("Not yet saved").waitFor();
  await board.getByText("0 B").waitFor();
  await board.getByText("Live times unavailable").waitFor();
  assert.equal(await identifying.count(), 0);
  assert.equal(await board.locator("article").count(), 0);
  status = { ...status, delay: 0 };
  await board.getByText("Out of view").waitFor();
  assert.equal(await identifying.innerText(), "Identifying cars (2)");
  assert.equal(await board.locator("article").count(), 1);
  assert.equal(await board.locator(".timingExits > span").count(), 2);
  const card = board.locator("article").first();
  assert.match(await card.innerText(), /23 laps/);
  assert.match(await card.innerText(), /≈ 6.123/);
  await button("Settings", page).click();
  const settings = page.getByRole("dialog", { name: "Settings", exact: true });
  await settings.waitFor();
  await page.keyboard.press("Escape");
  await settings.waitFor({ state: "hidden" });
  await board.waitFor();
  await page.setViewportSize({ width: 360, height: 800 });
  await button("简体中文", page).click();
  await card.getByText("车辆身份待确认").waitFor();
  await identifying.getByText("正在确认车辆身份").waitFor();
  await board.getByText("最近离场").waitFor();
  const endRun = button("结束出车");
  const endPosition = () =>
    endRun.evaluate((el) => [el.offsetLeft, el.offsetTop]);
  const withCount = await endPosition();
  assert.ok(
    await home
      .locator(".liveCamera")
      .evaluate((el) => el.scrollWidth <= el.clientWidth),
  );
  status = { ...status, identifying: undefined };
  await identifying.waitFor({ state: "detached" });
  assert.deepEqual(await endPosition(), withCount);
  status = { ...status, cars: [], identifying: 1 };
  await card.waitFor({ state: "detached" });
  assert.equal(await identifying.innerText(), "正在确认车辆身份 (1)");
  assert.doesNotMatch(await home.innerText(), /正在找车|等待车辆入场/);
  await button("返回相机").press("Escape");
  await picture.waitFor();
  assert.equal(await identifying.innerText(), "正在确认车辆身份 (1)");
  assert.doesNotMatch(
    await home.innerText(),
    /正在找车|等待车辆上场行驶|等待车辆入场/,
  );
  await button("计时大屏").press("Enter");
  await board.waitFor();
  status = { ...status, selected_only: true };
  await home.getByText(/帧率偏低/).waitFor();
  await board.getByText(/返回相机画面选择车辆/).waitFor();
  assert.equal(await identifying.count(), 0);
  await button("返回相机").press("Escape");
  await picture.waitFor();
  assert.ok(
    await button("计时大屏").evaluate((el) => document.activeElement === el),
  );
  await page.setViewportSize({ width: 2560, height: 1370 });
  await button("计时大屏").press("Space");
  await board.waitFor();
  await button("English", page).click();
  status = { ...status, selected_only: false };
  await identifying.getByText("Identifying cars").waitFor();
  status = undefined;
  await board.getByText("Live times unavailable").waitFor();
  assert.equal(await identifying.count(), 0);
  assert.equal(await home.locator(".liveState.live").count(), 0);
  await page.unroute(path);
  await board.locator("article").first().waitFor();
  await button("Back to camera").press("Enter");
  await page.setViewportSize(viewport);
  await picture.waitFor();
  await home.locator(".runSummary tbody tr").first().waitFor();
  assert.equal((await read("live")).run_id, live.run_id);
  console.log(
    "Timing board, stale status, keyboard and bilingual layouts passed.",
  );
}
