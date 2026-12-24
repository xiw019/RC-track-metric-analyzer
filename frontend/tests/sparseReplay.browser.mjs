import assert from "node:assert/strict";

export async function checkSparseReplay(page, origin) {
  // Leave the shared recording intact. F20–24 have no rows, even lost ones.
  await page.route("**/api/videos/*/editor", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    const [car] = json.result.cars;
    car.samples = car.samples.filter(({ frame }) => frame < 20 || frame >= 25);
    for (const frame of [0, 25]) car.samples.find((row) => row.frame === frame).reidentified = true;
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
  await page.locator("[data-analysis-desk]").getByRole("button", { name: "All tools", exact: true }).click();
  await page.getByRole("button", { name: "Frame data", exact: true }).click();

  const slider = page.getByRole("slider", { name: /playback position/i });
  const details = page.locator(".frame-details");
  const boxes = page.locator(".rp-overlay g[opacity] > rect:first-child");
  async function read(frame) {
    await slider.fill(String(frame));
    await details.getByText("F" + frame, { exact: true }).waitFor();
    return {
      frame,
      center: await details.locator(".coords").first().locator("b").allTextContents(),
      current: await details.locator('[aria-current="true"] span:first-child').allTextContents(),
      boxes: await boxes.evaluateAll((nodes) => nodes.map((rect) =>
        ["x", "y", "width", "height"].map((attr) => Number(rect.getAttribute(attr))),
      )),
    };
  }
  const missing = { frame: 20, center: ["X—", "Y—"], current: ["20"], boxes: [] };
  const found = { frame: 25, center: ["X250.0", "Y86.0"], current: ["25"], boxes: [[240, 80, 20, 12]] };
  assert.deepEqual([await read(20), await read(25), await read(20)], [missing, found, missing]);
  assert.equal(await details.locator('[aria-current="true"] span:nth-child(2)').innerText(), "No data");
  assert.match(await page.locator(".car-camera").first().getAttribute("aria-label"), /No data/);
  await page.getByText("Gap at F20–24", { exact: true }).waitFor();
  await page.getByRole("button", { name: "Before gap", exact: true }).click();
  assert.equal(await slider.inputValue(), "19");
  await page.getByRole("button", { name: "View gap", exact: true }).click();
  assert.equal(await slider.inputValue(), "20");
  const jump = async (name, frame) => {
    const button = page.getByRole("button", { name, exact: true });
    await button.press("Enter");
    await details.getByText("F" + frame, { exact: true }).waitFor();
    assert.equal(await slider.inputValue(), String(frame));
  };
  await jump("Last frame before gap", 19);
  await jump("Next gap", 20);
  await jump("Review ReID match", 25);
  await jump("Review ReID match", 0);
  await jump("Review ReID match", 25);
  await jump("Previous gap", 20);
  console.log("Sparse replay keeps frame data, gap navigation and wrapping ReID jumps aligned.");
}
