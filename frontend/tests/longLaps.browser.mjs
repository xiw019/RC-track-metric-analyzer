import assert from "node:assert/strict";

// Exercise the production picker with a long Run and a simulated live camera.
export async function checkLongLaps(page, origin) {
  const button = (name) => page.getByRole("button", { name, exact: true });
  const [{ id: activity }] = await (await page.request.get(origin + "/api/activities")).json();
  const run = "b".repeat(24), stint = "c".repeat(24);
  const journal = origin + "/api/practice/" + activity + "/runs/" + run;
  let count = 1000, name = "Green";
  const traces = [];
  const late = Promise.withResolvers();
  await page.route("**/api/live", (route) => route.fulfill({
    json: {
      state: "live", capture_id: "3".repeat(24), automatic: true, activity_id: activity, run_id: run,
      run_name: "Endurance", tracking: true, seconds: 12000,
      cars: [{ id: 5, name, laps: [], count, best: 10, current: 2 }],
      width: 320, height: 180, recordings: 0, behind: 0, device: "Test",
      area: [[0, 0], [320, 0], [320, 180]], finish: [[160, 0], [160, 90]],
      storage: "continuous", error: "",
    },
  }));
  await page.route("**/api/live/frame?*", (r) => r.fulfill({ status: 204 }));
  const metrics = origin + "/api/activities/" + activity + "/runs/" + run + "/metrics?source=live";
  await page.route(metrics, (route) => {
    const values = { laps: count, last: 10, best: 10, average: 10, consistency: 100, ideal: null, peak_speed: null,
      average_speed: null, distance: null, peak_g: null, observed: null };
    const laps = Array.from({ length: count }, (_, i) => ({
      id: stint + "/" + (i + 1), car: stint, number: i + 1, duration: 10, start: i * 10,
      estimated: false, missed: null, sectors: null,
    }));
    return route.fulfill({ json: {
      session_id: activity, run_id: run, source: "live", open: true, finish: { placed: true, default: false },
      lap_length: null, laps, vehicles: [{ ...values, vehicle_id: "green", cars: [stint] }],
      cars: [{ ...values, id: stint, label: name, review: false, on_track: true, vehicle_id: "green", vehicle: 5 }],
    } });
  });
  await page.route(journal + "/laps/" + stint + "/*", async (route) => {
    const lap = Number(route.request().url().split("/").at(-1));
    const first = !traces.includes(lap);
    traces.push(lap);
    if (lap === 2 && first) return route.fulfill({ status: 503, json: {} });
    if (lap === 3) await late.promise;
    return route.fulfill({
      json: { view: run, width: 1024, height: 100, points: [[0, 1, lap, 1, true], [1, 2, lap, 2, false]] },
    });
  });

  await page.goto(origin);
  await page.locator(".runSummary td").filter({ hasText: /^1000$/ }).waitFor();
  await button("Lap Analysis").click();
  const list = page.locator(".runLaps");
  const laps = list.locator("section button");
  const selected = laps.nth(767);
  const focused = (lap) => lap.evaluate((el) => el === document.activeElement);
  for (const label of ["Lap 768", "圈次 768"]) {
    assert.ok(await selected.evaluate((el, text) => {
      const selection = window.getSelection();
      selection.removeAllRanges();
      return window.find(text) && el.contains(selection.anchorNode);
    }, label), "Find in page missed " + label);
    await button(label + " 10.000 s").waitFor();
    await button(label === "Lap 768" ? "简体中文" : "English").click();
  }
  await selected.focus();
  await page.keyboard.press("Tab");
  assert.ok(await focused(laps.nth(768)));
  await page.keyboard.press("Shift+Tab");
  assert.ok(await focused(selected));
  await page.keyboard.press("Enter");
  await page.getByText("Green · 768", { exact: true }).waitFor();
  assert.equal(await button("Review identity").count(), 0, "An active capture must stay read-only");
  const paths = page.locator(".runPath path");
  await paths.first().waitFor({ state: "attached" });
  const offset = await list.evaluate((el) => el.scrollTop);
  assert.ok(offset > 0);

  // Test the append and roster-only refresh independently.
  count++;
  await laps.nth(1000).waitFor({ state: "attached" });
  name = "Mint";
  await page.getByText("Mint · 768", { exact: true }).waitFor();
  assert.equal(await list.evaluate((el) => el.scrollTop), offset);
  assert.ok(await focused(selected));
  assert.equal(await selected.getAttribute("aria-pressed"), "true");
  assert.deepEqual(traces, [768]);

  for (let i = 768; i < 773; i++) await laps.nth(i).click();
  assert.equal(await list.locator('[aria-pressed="true"]').count(), 6);
  assert.ok(await laps.last().isDisabled());
  await paths.nth(5).waitFor({ state: "attached" });
  assert.deepEqual(traces, [768, 769, 770, 771, 772, 773]);
  const clear = list.getByRole("button", { name: "Clear", exact: true });
  assert.equal(await list.locator("section button:disabled").count(), count - 6);
  await clear.focus();
  await page.keyboard.press("Tab");
  assert.ok(await focused(selected));
  await page.keyboard.press("Space");
  assert.equal(await list.locator("section button:disabled").count(), 0);
  await page.keyboard.press("Shift+Tab");
  assert.ok(await focused(laps.nth(766)));
  await selected.click();
  await laps.nth(768).click();
  assert.equal(await list.locator("section button:disabled").count(), 0);
  await laps.nth(768).click();
  assert.equal(await list.locator("section button:disabled").count(), count - 6);
  await clear.click();
  assert.equal(await list.locator('[aria-pressed="true"]').count(), 0);
  assert.ok(await laps.last().isEnabled());

  traces.length = 0;
  await laps.first().click();
  await paths.first().waitFor({ state: "attached" });
  await laps.nth(1).click();
  await button("Retry").click();
  await paths.nth(1).waitFor({ state: "attached" });
  assert.deepEqual(traces, [1, 2, 2]);

  const pending = journal + "/laps/" + stint + "/3";
  const started = page.waitForRequest(pending);
  await laps.nth(2).click();
  await started;
  const aborted = page.waitForEvent("requestfailed", (r) => r.url() === pending);
  await clear.click();
  late.resolve();
  await aborted;
  assert.equal(await page.locator(".runLegend").count(), 0);
  assert.equal(await paths.count(), 0);
  console.log("Long Run keyboard, scroll, trace reuse, retry and cancellation passed.");
}
