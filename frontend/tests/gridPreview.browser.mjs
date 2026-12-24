import assert from "node:assert/strict";

export async function checkGridPreview(page, origin) {
  // Seed a regular tile fit on the oval without changing the stored setup.
  await page.route("**/api/videos/*/editor", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    const marks = [0, 2, 4, 6].flatMap((row) =>
      [0, 4, 8, 12].map((col) => [10 + 25 * col, 10 + 25 * row, col, row]),
    );
    Object.assign(json.video.calibration, {
      width: 6, height: 3, points: [[10, 10], [310, 10], [310, 160], [10, 160]],
      tile_points: marks, use_grid: false,
    });
    await route.fulfill({ response, json });
  }, { times: 1 });
  const writes = [];
  page.on("request", (r) => { if (r.method() === "PUT") writes.push(r.url()); });
  const button = (name, scope = page) => scope.getByRole("button", { name, exact: true });
  await page.goto(origin);
  await page.locator(".actRun .actOpen").first().click();
  await button("Track setup", page.locator("[data-analysis-desk]")).click();
  await button("Adjust the grid").click();
  const edit = page.getByRole("button", { name: /Edit tile fit/ });
  const outer = page.locator("dialog.tf-modal");
  await page.route("**/api/videos/*/frames/*", (route) =>
    route.fulfill({ contentType: "image/jpeg", body: "broken" }), { times: 1 });
  await edit.click();
  await outer.getByText("Reference frame unavailable. Close and reopen to retry.").waitFor();
  assert.ok(await button("Preview fit", outer).isDisabled());
  await page.keyboard.press("Escape");
  await outer.waitFor({ state: "hidden" });
  await edit.click();
  const inner = page.locator("dialog.gi-modal");
  async function checkZoom(dialog) {
    const image = dialog.getByAltText("Calibration reference frame");
    await dialog.locator(".cal-plane > svg").waitFor();
    const fit = await image.boundingBox();
    assert.ok(fit.width > 0 && fit.height > 0);
    await button("Zoom in", dialog).click();
    const zoomed = await image.boundingBox();
    assert.ok(Math.abs(zoomed.width - 2 * fit.width) < 1);
    assert.ok(Math.abs(zoomed.height - 2 * fit.height) < 1);
    await button("Zoom out", dialog).click();
  }
  await checkZoom(outer);
  const column = outer.getByLabel("X · column");
  const preview = button("Preview fit", outer);
  assert.equal(await column.inputValue(), "4");
  await column.fill("5");
  await preview.click();
  await inner.waitFor();
  await checkZoom(inner);
  await page.keyboard.press("Escape");
  await inner.waitFor({ state: "hidden" });
  assert.ok(await outer.isVisible(), "Escape discarded the tile draft");
  assert.equal(await column.inputValue(), "5");
  await outer.locator("button:focus").filter({ hasText: "Preview fit" }).waitFor();
  await page.keyboard.press("Escape");
  await outer.waitFor({ state: "hidden" });
  assert.deepEqual(writes, []);
  console.log("Escape dismissed just the preview and kept the tile draft and keyboard focus.");
}
