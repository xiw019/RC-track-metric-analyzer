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

async function checkBoundaryDrag(page, dialog) {
  await page.locator("button.track-limits-toggle").click();
  const handles = dialog.locator(".dm-handle");
  const save = dialog.getByRole("button", { name: "Save limits" });
  const outline = () => handles.evaluateAll((nodes) =>
    nodes.map((p) => [p.cx.baseVal.value, p.cy.baseVal.value]),
  );
  async function drag() {
    const { x, y, width, height } = await handles.first().boundingBox();
    const left = x + width / 2, top = y + height / 2;
    await page.mouse.move(left, top);
    await page.mouse.down();
    await page.mouse.move(left + 20, top + 16, { steps: 4 });
    return { left, top };
  }

  await dialog.getByRole("button", { name: "Detect boundary", disabled: false }).waitFor();
  const saved = await outline();
  assert.equal(saved.length, 4);
  const { left, top } = await drag();
  await page.mouse.up();
  const draft = await outline();
  // Even on a letterboxed map the moved handle should end under the pointer.
  const end = await handles.first().boundingBox();
  assert.ok(Math.abs(end.x + end.width / 2 - left - 20) < 1);
  assert.ok(Math.abs(end.y + end.height / 2 - top - 16) < 1);
  assert.deepEqual(draft.slice(1), saved.slice(1));
  for (const cancel of ["Escape", "lost capture"]) {
    const { left, top } = await drag();
    for (const name of ["Save limits", "Undo", "Clear"])
      assert.ok(await dialog.getByRole("button", { name, exact: true }).isDisabled());
    assert.notDeepEqual(await outline(), draft);
    if (cancel === "Escape") {
      await page.keyboard.down("Escape");
      await page.keyboard.down("Escape"); // A held key must not also close the editor.
      await page.keyboard.up("Escape");
    } else {
      await handles.first().evaluate((node) =>
        node.addEventListener("pointermove", (e) => node.releasePointerCapture(e.pointerId), { once: true }),
      );
      await page.mouse.move(left + 40, top + 32, { steps: 3 });
    }
    await page.mouse.up();
    assert.ok(await dialog.isVisible(), cancel + " discarded the draft");
    assert.deepEqual(await outline(), draft);
    assert.ok(await save.isEnabled());
  }
  const undo = dialog.getByRole("button", { name: "Undo" });
  await undo.click();
  assert.deepEqual(await outline(), saved);
  assert.ok(await save.isDisabled());

  // A long touch drag must not turn into page scrolling and cancel the edit.
  const input = await page.context().newCDPSession(page);
  const { x, y, width, height } = await handles.first().boundingBox();
  const touch = (type, offset) => input.send("Input.dispatchTouchEvent", {
    type, touchPoints: offset == null ? [] : [{ x: x + width / 2 + offset, y: y + height / 2 + offset }],
  });
  await touch("touchStart", 0);
  await touch("touchMove", 16);
  await touch("touchMove", 32);
  await touch("touchEnd");
  await input.detach();
  await dialog.getByRole("button", { name: "Save limits", disabled: false }).waitFor();
  assert.notDeepEqual((await outline())[0], saved[0]);
  await undo.click();
  assert.deepEqual(await outline(), saved);
  await page.keyboard.press("Escape");
  await dialog.waitFor({ state: "hidden" });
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
  await checkBoundaryDrag(page, dialog);
  assert.equal(reads, 3);
  page.off("request", countReads);
  assert.deepEqual(writes.slice(before), Array(2).fill(["PUT", new URL(calibration).pathname]));
  console.log("Clearing and redrawing limits refreshes the report. Retry only reads it.");
}
