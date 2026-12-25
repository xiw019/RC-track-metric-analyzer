import assert from "node:assert/strict";

export async function checkLongRuns(page, origin) {
  const writes = [];
  page.on("request", (request) => {
    if (request.url().includes("/api/") && request.method() !== "GET")
      writes.push(request.url());
  });
  const list = origin + "/api/activities";
  const sessions = await (await page.request.get(list)).json();
  const owner = sessions.find((s) => s.runs.some((r) => r.timing));
  const timed = owner.runs.find((r) => r.timing);
  const id = (n) => n.toString(16).padStart(24, "0");
  const runs = Array.from({ length: 240 }, (_, i) => ({
    id: id(i + 1),
    name: `Heat ${i + 1} ` + "Long course qualifying ".repeat(i % 5),
    notes: "Front tyres changed after warmup.\n".repeat(i % 4),
    sources: Array.from({ length: i % 3 }, (_, j) => ({
      id: id(1000 + 2 * i + j),
      name: `Camera ${j + 1} - ${"long straight ".repeat(4)}.mp4`,
      available: j === 0 && i % 4 !== 1,
      tracked: true,
    })),
  }));
  Object.assign(runs[212], { id: timed.id, timing: true });
  await page.route(list, (r) => r.fulfill({ json: [{ ...owner, runs }] }));
  const row = page.locator(`[data-run-id="${timed.id}"]`);
  const timing = row.locator("[data-run-timing]");
  for (const width of [1366, 720]) {
    await page.setViewportSize({ width, height: 800 });
    await page.goto(origin);
    const link = row
      .locator("button:enabled")
      .filter({ hasText: "Link video" });
    await link.scrollIntoViewIfNeeded();
    await link.press("Tab");
    assert.ok(await timing.evaluate((el) => el === document.activeElement));
    await page.keyboard.press("Enter");
    await page.locator(".runSummary tbody tr").first().waitFor();
    await page.locator(".backToRuns").press("Enter");
    await row.locator("[data-run-timing]:focus").waitFor();
    // Allow nearby variable-height cards to settle without measuring every Run.
    assert.ok(
      await timing.evaluate(async (el) => {
        await document.fonts.ready;
        for (let n = 0; n < 3; n++) await new Promise(requestAnimationFrame);
        const { x, y, width, height } = el.getBoundingClientRect();
        return (
          el === document.activeElement &&
          x >= 0 &&
          x + width <= innerWidth &&
          y >= 0 &&
          y + height <= innerHeight &&
          el.contains(document.elementFromPoint(x + width / 2, y + height / 2))
        );
      }),
      `Run focus scrolled away at ${width}px`,
    );
    const summary = row.locator("details summary");
    await summary.scrollIntoViewIfNeeded();
    await summary.press("Enter");
    assert.equal(await row.locator("details[open]").count(), 0);
    await summary.press("Enter");
    const sources = row.locator("[data-link-id]");
    await sources.last().waitFor();
    assert.ok(await sources.first().isEnabled());
    assert.ok(await sources.last().isEnabled());
    assert.equal(await sources.last().innerText(), "Saved report");
    assert.ok(await row.evaluate((el) => el.scrollWidth <= el.clientWidth));
    // The native "end of document" shortcut differs on macOS.
    await page.keyboard.press(
      process.platform === "darwin" ? "Meta+ArrowDown" : "Control+End",
    );
    await page.waitForFunction(() =>
      Math.abs(document.documentElement.scrollHeight - innerHeight - scrollY) <= 1,
    );
    await page.evaluate(() => new Promise(requestAnimationFrame));
    assert.ok(await page.locator("[data-run-id]").last().evaluate((el) =>
      el.getBoundingClientRect().bottom <= innerHeight,
    ));
  }
  assert.deepEqual(writes, []);
}
