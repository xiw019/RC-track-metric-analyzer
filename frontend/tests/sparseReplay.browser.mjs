import assert from "node:assert/strict";

export async function checkSparseReplay(page, origin) {
  // Leave the shared recording intact. F20–24 have no rows, even lost ones.
  await page.route("**/api/videos/*/editor", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    const [car] = json.result.cars;
    car.samples = car.samples.filter(({ frame }) => frame < 20 || frame >= 25);
    // After the gap, array slots 20 and 25 hold positions on opposite sides of the image.
    Object.assign(car.samples.find((row) => row.frame === 25), {
      x: 250, y: 86, bbox: [240, 80, 20, 12],
    });
    Object.assign(car.samples.find((row) => row.frame === 30), {
      x: 50, y: 60, bbox: [40, 54, 20, 12],
    });
    await route.fulfill({ response, json });
  }, { times: 1 });
  await page.goto(origin);
  await page.locator(".actRun .actOpen").first().click();
  await page.locator("[data-analysis-desk]").getByRole("button", { name: "Tracking", exact: true }).click();

  const slider = page.getByRole("slider", { name: "Playback position", exact: true });
  const boxes = page.locator(".rp-overlay g[opacity] > rect:first-child");
  async function read(frame) {
    await slider.fill(String(frame));
    await page.waitForFunction((at) => {
      const video = document.querySelector(".rp-scene video");
      if (video) return !video.seeking;
      const img = document.querySelector(".rp-scene img");
      return img?.complete && img.src.endsWith("/frames/" + at);
    }, frame);
    return {
      frame,
      boxes: await boxes.evaluateAll((nodes) => nodes.map((rect) =>
        ["x", "y", "width", "height"].map((attr) => Number(rect.getAttribute(attr))),
      )),
    };
  }
  const missing = { frame: 20, boxes: [] };
  const found = { frame: 25, boxes: [[240, 80, 20, 12]] };
  assert.deepEqual([await read(20), await read(25), await read(20)], [missing, found, missing]);
  await page.getByText("Gap at F20–24", { exact: true }).waitFor();
  await page.getByRole("button", { name: "Before gap", exact: true }).click();
  assert.equal(await slider.inputValue(), "19");
  await page.getByRole("button", { name: "View gap", exact: true }).click();
  assert.equal(await slider.inputValue(), "20");
  const jump = async (name, frame) => {
    await page.getByRole("button", { name, exact: true }).press("Enter");
    assert.equal(await slider.inputValue(), String(frame));
  };
  await jump("Last frame before gap", 19);
  await jump("Next gap", 20);
  await slider.fill("25");
  await jump("Previous gap", 20);
  console.log("Sparse tracking keeps saved boxes and gap navigation aligned in the Cars step.");
}
