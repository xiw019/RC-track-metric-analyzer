import assert from "node:assert/strict";

// Reuse the 20 Hz mixed Run fixture. Only the clock alignment changes.
export async function checkRunReplay(browser, origin, sessions) {
  for (const [offset, expected] of [
    [null, null],
    [0, [172, 347, 223]],
    [2, [132, 307, 183]],
    [-1, [192, 367, 243]],
  ]) {
    const page = await browser.newPage();
    try {
      page.setDefaultTimeout(15000);
      const fixtures = structuredClone(sessions);
      const [front, side] = fixtures.find((s) => s.name === "Morning").runs[0].sources;
      front.offset_s = 0;
      side.offset_s = offset;
      await page.route("**/api/activities/*/runs/*/results", async (route) => {
        const response = await route.fetch();
        const index = await response.json();
        await route.fulfill({ response, json: { ...index, sources: [front, side] } });
      });
      const writes = [], media = [];
      page.on("request", (r) => {
        if (r.method() === "PUT") writes.push(r.url());
        if (r.url().includes("/api/videos/")) media.push(r.url());
      });
      await page.goto(origin);
      await page.locator(".sessionRail .actPick").filter({ hasText: "Morning" }).click();
      await page.getByRole("button", { name: "Open run", exact: true }).click();
      await page.locator(".runResultChoice select").selectOption(front.id);
      await page.getByRole("button", { name: "Front", exact: true }).click();
      const scope = page.locator(".runReplay");
      const camera = scope.locator("select");
      const frames = scope.locator("input");
      const bounds = () => frames.evaluate((input) => [+input.min, +input.max, +input.value]);
      async function open(id) {
        await camera.selectOption(id);
        await page.waitForFunction((id) => {
          const v = document.querySelector(".runReplay video");
          return v?.src.includes(id) && v.readyState > 1 && !v.seeking;
        }, id);
        assert.equal(await scope.locator("video").count(), 1);
      }
      await camera.waitFor();
      for (const link of [front, side]) {
        const option = `option[value="${link.id}"]`;
        assert.equal(await camera.locator(option).textContent(),
          await page.locator(".runResultChoice select").locator(option).textContent());
      }
      assert.deepEqual(media, [], "Do not open recordings before the viewer selects a camera");
      if (offset === null) {
        const metadata = origin + "/api/videos/" + front.id;
        await page.route(metadata, (route) => route.fulfill({ status: 503 }), { times: 1 });
        await camera.selectOption(front.id);
        await scope.getByText("Video unavailable").waitFor();
        await scope.getByRole("button", { name: "Retry" }).click();
      }
      await open(front.id);
      assert.deepEqual((await bounds()).slice(0, 2), [172, 347]);
      await frames.fill("223");
      await open(side.id);
      if (offset === null) {
        await scope.getByLabel("Time in clip").waitFor();
        assert.deepEqual((await bounds()).slice(0, 2), [0, 389]);
      } else {
        await scope.getByLabel("Elapsed time in lap").waitFor();
        assert.deepEqual(await bounds(), expected);
      }
      await camera.selectOption("");
      assert.equal(await scope.locator("video").count(), 0);
      assert.equal(await page.locator(".runResultChoice select").inputValue(), front.id);
      assert.deepEqual(writes, [], "Camera selection must never adopt a result");
    } finally {
      await page.close();
    }
  }
}
