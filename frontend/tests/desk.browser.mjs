import assert from "node:assert/strict";

// Run against an isolated library whose first Run has two comparable laps.
// The caller owns the Playwright browser, login, artifacts and test data.
export async function checkDesk(page, capture = async () => {}) {
  const frame = page.frameLocator("iframe").first();
  const get = (selector) => frame.locator(selector);
  const tab = async (n) => {
    await get("#primary button").nth(n).click();
    assert.equal(
      await get("#primary button")
        .nth(n)
        .evaluate((b) => b.classList.contains("on")),
      true,
    );
    await page.waitForTimeout(350);
  };
  await get("#lap0_0").waitFor({ timeout: 45000 });
  assert.equal(await get("#primary button").count(), 2);
  await get("#lap0_0 input").check();
  await get(".overviewTables input").nth(1).check();
  const requests = [];
  const listen = (request) => {
    if (request.method() !== "GET" && request.url().includes("/api/"))
      requests.push(new URL(request.url()).pathname);
  };
  page.on("request", listen);
  const stats = [];
  try {
    for (const [width, height] of [
      [1080, 720],
      [1366, 768],
      [1440, 900],
      [2560, 1370],
    ]) {
      await page.setViewportSize({ width, height });
      for (const n of [0, 1]) {
        await tab(n);
        assert.equal(await page.locator("iframe").count(), 1);
        assert.equal(await page.locator(".stepper,.race-player").count(), 0);
        if (n === 0) await get("#slider").fill("355");
        if (n === 1) await get("#slider").fill("84");
        await page.waitForTimeout(400);
        await capture(width + "_" + n);
      }
    }
    await tab(1);
    await get("#focusA").waitFor();
    await get("#focusB").waitFor();
    await frame
      .getByRole("button", { name: "Acceleration", exact: true })
      .click();
    await frame.getByRole("button", { name: "Lat G", exact: true }).click();
    for (const unit of ["mph", "km/h"]) {
      const position = await get("#slider").inputValue();
      await frame.getByRole("button", { name: unit, exact: true }).click();
      assert.equal(await get("#slider").inputValue(), position);
      const readings = await get("#slider").evaluate((input) => {
        const w = input.ownerDocument.defaultView;
        const canvas = input.ownerDocument.getElementById("chart");
        const ctx = canvas.getContext("2d");
        let strokes = 0;
        const start = ctx.stroke;
        ctx.stroke = function (...args) {
          strokes++;
          return start.apply(this, args);
        };
        const trace = [],
          delays = [];
        try {
          for (let i = 0; i <= 200; i++) {
            input.value = String(i);
            const t = w.performance.now();
            input.dispatchEvent(new w.Event("input", { bubbles: true }));
            delays.push(w.performance.now() - t);
            trace.push(
              ["speed", "dist", "gap", "lat", "long", "where"].map(
                (id) => input.ownerDocument.getElementById(id).textContent,
              ),
            );
          }
        } finally {
          ctx.stroke = start;
        }
        delays.sort((a, b) => a - b);
        return { trace, strokes, median: delays[100], p95: delays[190] };
      });
      assert.notEqual(readings.trace[0][1], readings.trace.at(-1)[1]);
      stats.push({ unit, ...readings });
    }
    const position = await get("#slider").inputValue();
    await get("[data-language]").click();
    await frame.getByRole("button", { name: "English", exact: true }).waitFor();
    assert.equal(await get("[data-language]").innerText(), "English");
    assert.equal(await get("#slider").inputValue(), position);
    await capture("zh");
    await get("[data-language]").click();
    await get("#slider").press("Escape");
    await page.locator(".actRun .actOpen").first().click();
    await get("#lap0_0").waitFor();
    assert.deepEqual(requests, []);
  } finally {
    page.off("request", listen);
  }
  return stats;
}
