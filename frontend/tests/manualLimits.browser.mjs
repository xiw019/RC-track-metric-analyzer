import assert from "node:assert/strict";

export function editorHeaders(route) {
  const headers = route.request().headers();
  const keys = ["x-rc-session", "x-rc-run", "x-rc-source"];
  if (headers["x-rc-setup"]) keys.push("x-rc-setup");
  for (const key of keys) assert.ok(headers[key], key);
  return Object.fromEntries(keys.map((key) => [key, headers[key]]));
}

async function drawRing(page, dialog, corners) {
  const box = await dialog.locator(".dm-map image").boundingBox();
  for (const [x, y] of corners)
    await page.mouse.click(box.x + box.width * x, box.y + box.height * y);
  await dialog.getByRole("button", { name: "Close shape" }).click();
}

export async function drawLimits(page, dialog) {
  await dialog.getByRole("button", { name: "Detect boundary", disabled: false }).waitFor();
  await drawRing(page, dialog, [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]);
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
  const warning = dialog.getByRole("alert");
  const undo = dialog.getByRole("button", { name: "Undo" });
  async function rejectDrop(x, y) {
    const box = await dialog.locator(".dm-map image").boundingBox();
    await drag();
    await page.mouse.move(box.x + x * box.width, box.y + y * box.height);
    await page.mouse.up();
    assert.deepEqual(await outline(), saved, "Invalid drop changed the boundary");
    assert.ok(await warning.isVisible());
  }

  await rejectDrop(0.91, 0.49); // Cross the opposite edge.
  assert.ok(await save.isDisabled());
  assert.ok(await undo.isDisabled());
  const { left, top } = await drag();
  await page.mouse.up();
  assert.ok(await warning.isHidden());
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

  await drawRing(page, dialog, [[0.43, 0.43], [0.57, 0.43], [0.5, 0.57]]);
  const remove = dialog.getByRole("button", { name: "Remove exclusion 1" });
  await rejectDrop(0.55, 0.55); // Leave part of the exclusion outside.
  await remove.press("Enter");
  await remove.waitFor({ state: "hidden" });
  assert.ok(await dialog.evaluate((node) => node.contains(document.activeElement)));
  await page.keyboard.press("Control+z");
  await remove.waitFor();
  assert.ok(await warning.isHidden());
  await undo.click();
  assert.ok(await remove.isHidden(), "A rejected drag consumed an undo step");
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
