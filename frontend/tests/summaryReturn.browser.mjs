import assert from "node:assert/strict";

export async function checkSummaryReturn(page, origin) {
  const list = origin + "/api/activities";
  const sessions = await (await page.request.get(list)).json();
  const owner = sessions.find((s) => s.runs[0]?.sources.length === 2);
  const runs = owner.runs.slice(0, 2);
  await page.route(list, (r) => r.fulfill({ json: [{ ...owner, runs }] }));
  const timing = page.locator(
    `[data-run-id="${runs[1].id}"] [data-run-timing]`,
  );
  const summary = origin + "/api/activities/" + owner.id + "/vehicles/summary";
  const history = page.locator(".practiceHistory .sessionDashboard");
  const position = () =>
    timing.evaluate(async (el) => {
      await document.fonts.ready;
      for (let i = 0; i < 3; i++) await new Promise(requestAnimationFrame);
      const { top, bottom } = el.getBoundingClientRect();
      return {
        focused: el === document.activeElement,
        visible: top >= 0 && bottom <= innerHeight,
        scrollY,
      };
    });

  async function hold(url) {
    const gate = Promise.withResolvers();
    await page.route(
      url,
      async (r) => {
        await gate.promise;
        await r.continue();
      },
      { times: 1 },
    );
    return gate.resolve;
  }

  for (const [width, height, action, readOnly] of [
    [1366, 768, "stay"],
    [1366, 768, "move"],
    [360, 800, "stay"],
    [360, 800, "scroll"],
    [360, 800, "stay", true],
    [360, 800, "scroll", true],
  ]) {
    await page.setViewportSize({ width, height });
    const ready = readOnly && (await hold(origin + "/api/events"));
    await page.goto(origin);
    if (!readOnly) await history.waitFor();
    await timing.press("Enter");
    await page.locator(".runSummary tbody tr").first().waitFor();
    const release = await hold(summary);
    const requested = page.waitForRequest(summary);
    await page.locator(".backToRuns").press("Enter");
    await timing.and(page.locator(":focus")).waitFor();
    const before = await position();
    assert.ok(before.focused && before.visible);
    if (action === "move") await page.keyboard.press("Shift+Tab");
    if (action === "scroll") {
      assert.ok(before.scrollY > 0);
      await page.mouse.wheel(0, -2000);
      await page.waitForFunction(() => scrollY === 0);
    }
    const active = await page.locator(":focus").elementHandle();
    // Removing the read-only banner can scroll the page without driver input.
    if (ready) ready();
    await requested;
    if (readOnly) {
      const during = await position();
      if (action === "scroll") assert.equal(during.scrollY, 0);
      else assert.ok(during.visible);
    }
    const loaded = page.waitForResponse(summary);
    release();
    await (await loaded).finished();
    await history.waitFor();
    const after = await position();
    assert.ok(await active.evaluate((el) => el === document.activeElement));
    if (action === "stay")
      assert.ok(after.visible, `Run hidden after summary at ${width}px`);
    if (action === "move") assert.ok(!after.focused);
    if (action === "scroll") assert.equal(after.scrollY, 0);
  }
}
