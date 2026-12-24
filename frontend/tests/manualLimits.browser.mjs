import assert from "node:assert/strict";

export function editorHeaders(route) {
  const headers = route.request().headers();
  const keys = ["x-rc-session", "x-rc-run", "x-rc-source"];
  if (headers["x-rc-setup"]) keys.push("x-rc-setup");
  for (const key of keys) assert.ok(headers[key], key);
  return Object.fromEntries(keys.map((key) => [key, headers[key]]));
}

export async function drawLimits(page, dialog) {
  await dialog.getByRole("button", { name: "Detect boundary", disabled: false }).waitFor();
  const box = await dialog.locator(".dm-map image").boundingBox();
  const corners = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]];
  for (const [x, y] of corners)
    await page.mouse.click(box.x + box.width * x, box.y + box.height * y);
  await dialog.getByRole("button", { name: "Close shape" }).click();
}

export async function checkManualLimits({ page, button, recording, writes, car }) {
  const calibration = recording + "/calibration";
  const telemetry = recording + "/results";
  const dialog = page.locator("dialog.dm-modal");
  const before = writes.length;
  let reads = 0;
  const countReads = (r) => {
    if (r.method() === "GET" && r.url() === telemetry) reads++;
  };
  page.on("request", countReads);

  await button("Track limits · On").click();
  await button("Clear", dialog).click();
  const cleared = page.waitForResponse(telemetry, { timeout: 5000 });
  await button("Remove limits", dialog).click();
  assert.equal((await (await cleared).json()).calibration.drive_mask, null);
  assert.equal(reads, 1);

  await page.locator("button.track-limits-toggle").click();
  await drawLimits(page, dialog);

  // Save to the real server, but make the first report unreadable.
  await page.route(telemetry, (route) => route.fulfill({
    status: 200, headers: editorHeaders(route), contentType: "application/json", body: "{",
  }), { times: 1 });
  const saved = page.waitForResponse(calibration, { timeout: 5000 });
  await button("Save limits", dialog).click();
  const mask = (await (await saved).json()).drive_mask;
  assert.equal(mask.outer.length, 4);
  const warning = page.getByText("Changes saved. The report could not be refreshed.");
  await warning.waitFor({ timeout: 5000 });
  assert.equal(reads, 2);

  const recovered = page.waitForResponse(telemetry, { timeout: 5000 });
  await button("Refresh report").click();
  const report = await (await recovered).json();
  assert.deepEqual(report.calibration.drive_mask, mask);
  assert.equal(report.cars[0].name, "Copper");
  await warning.waitFor({ state: "hidden" });
  await button("Track limits · On").waitFor();
  assert.equal(await car.locator("option:checked").innerText(), "Copper");
  assert.equal(reads, 3);
  page.off("request", countReads);
  assert.deepEqual(writes.slice(before), Array(2).fill(["PUT", new URL(calibration).pathname]));
  console.log("Clearing and redrawing limits refreshes the report. Retry only reads it.");
}
