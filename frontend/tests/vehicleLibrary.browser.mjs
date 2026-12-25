import assert from "node:assert/strict";

export async function checkPhotoLimit({ page, home, button, select, field, read }) {
  const path = "live/photo-archive";
  const setting = button("Car photo limit");
  assert.equal(await setting.count(), 0);
  for (const policy of ["activity", "continuous", "photos"]) {
    await select("Timing mode").selectOption(policy);
    await setting.waitFor();
  }
  const dialog = home.getByRole("dialog", { name: "Car photo limit" });
  const limit = field("Maximum saved photos");
  await setting.click();
  await select("Archive setting").selectOption("limited");
  for (const invalid of ["", "-1", "1.5", "1e3", "1000001"]) {
    await limit.fill(invalid);
    assert.ok(await button("Save limit").isDisabled());
  }
  await limit.fill("0");
  await select("Archive setting").selectOption("unlimited");
  await select("Archive setting").selectOption("limited");
  assert.equal(await limit.inputValue(), "0");
  await limit.press("Escape");
  assert.deepEqual(await read(path), { count: 0, limit: null, revision: 0 });

  await page.setViewportSize({ width: 720, height: 800 });
  await button("简体中文", page).click();
  await button("车辆照片上限").click();
  await select("保存方式").selectOption("limited");
  const amount = field("最多保存照片数");
  await amount.fill("0");
  const modal = home.getByRole("dialog", { name: "车辆照片上限" });
  await modal.getByText(/含回收站/).waitFor();
  await modal.getByText("将暂停保存新的车辆照片。").waitFor();
  assert.ok(await modal.evaluate((el) => el.scrollWidth <= el.clientWidth));
  await amount.press("Enter");
  await modal.waitFor({ state: "hidden" });
  assert.equal((await read(path)).limit, 0);
  await button("English", page).click();
  await page.setViewportSize({ width: 1366, height: 768 });

  // Another picker saves first. Never replay a stale change on refresh.
  await setting.click();
  await limit.fill("2");
  const other = await page.request.put(new URL("/api/" + path, page.url()).href, {
    data: { limit: 4, revision: 1 },
  });
  assert.equal(other.status(), 200);
  await button("Save limit").click();
  await button("Reload photo limit", dialog).click();
  await home.locator(".photoArchive > [role=status]").filter({ hasText: /Limit 4/ }).waitFor();
  await setting.click();
  assert.equal(await limit.inputValue(), "4");
  await limit.fill("1");
  await button("Save limit").click();
  await dialog.waitFor({ state: "hidden" });
  assert.deepEqual(await read(path), { count: 0, limit: 1, revision: 3 });
}

async function checkIdentityEditor({ page, home, button, field, library, url }) {
  const name = field("Car name");
  const form = home.locator(".vlEdit");
  const scope = form.locator('input[name="cross_session"]');
  const target = home.locator(".vlTarget").filter({ hasText: "Test Mint" });
  const edit = button("Edit identity", target);

  await button("New identity").click();
  assert.equal(await scope.isChecked(), false);
  assert.equal(await form.locator('input[name="new_shell"]').count(), 0);
  await name.fill("Test Mint");
  await name.press("Enter");
  await target.waitFor();
  const mint = (await library()).identities.find((c) => c.name === "Test Mint");
  assert.equal(mint.cross_session, false);

  await edit.click();
  assert.equal(await home.getByText("Identity saved.").count(), 0);
  await scope.check();
  await name.fill("Uncommitted");
  await button("New identity").click();
  assert.equal(await name.inputValue(), "");
  assert.equal(await scope.isChecked(), false);
  await name.fill(mint.name);
  await button("Save identity").click();
  await button("Refresh library").waitFor();
  await scope.press("Escape");
  await form.waitFor({ state: "hidden" });
  assert.equal(await button("Refresh library").count(), 0);

  // A second editor changes just the scope. The first must not undo it on rename.
  await edit.click();
  const concurrent = await page.request.post(url, {
    data: {
      vehicle: mint.id,
      previous: mint.name,
      name: mint.name,
      previous_cross_session: false,
      cross_session: true,
    },
  });
  assert.equal(concurrent.status(), 200);
  await name.fill("Stale name");
  await button("Save identity").click();
  await button("Refresh library").waitFor();
  assert.equal(await name.inputValue(), "Stale name");
  await button("Refresh library").click();
  await target.getByText("Cross-session ReID").waitFor();
  await form.waitFor({ state: "hidden" });
  await edit.click();
  assert.ok(await scope.isChecked());
  await page.setViewportSize({ width: 720, height: 800 });
  await button("简体中文", page).click();
  await form.getByText(/允许本机 ReID 跨场次/).waitFor();
  assert.ok(await form.evaluate((el) => el.scrollWidth <= el.clientWidth));
  await scope.press("Space");
  await button("保存身份").click();
  await form.waitFor({ state: "hidden" });
  await button("English", page).click();
  await page.setViewportSize({ width: 1366, height: 768 });
  const saved = (await library()).identities.find((c) => c.id === mint.id);
  assert.deepEqual(saved, mint);
  return { target, mint };
}

async function checkShellChange({ page, home, button, field, target, tile, library, mint }) {
  const edit = button("Edit identity", target);
  const form = home.locator(".vlEdit");
  const change = form.locator('input[name="new_shell"]');
  await edit.click();
  await change.check();
  await field("Car name").press("Enter");
  await button("Confirm shell change").waitFor();
  assert.equal((await library()).identities.find((c) => c.id === mint.id).shell_revision, 1);
  await change.press("Escape");
  await edit.click();
  assert.equal(await change.isChecked(), false);
  await page.setViewportSize({ width: 720, height: 800 });
  await button("简体中文", page).click();
  await form.getByText("这辆车已换壳").click();
  await form.getByText(/换壳后无法撤销/).waitFor();
  assert.ok(await form.evaluate((el) => el.scrollWidth <= el.clientWidth));
  await button("确认换壳").click();
  await tile.getByText("旧车壳").waitFor();
  assert.equal(await target.locator("img").count(), 0);
  assert.equal(await tile.locator("img").count(), 1);
  await button("English", page).click();
  await page.setViewportSize({ width: 1366, height: 768 });
  await target.getByText("Body shell 2").waitFor();
  // The moved Stint stays selected for Undo.
  assert.equal(await tile.getAttribute("aria-pressed"), "true");
  assert.equal(await button("Confirm current identities").count(), 0);
  assert.equal(await button("Remove from training").count(), 0);
}

async function checkPhotoRemoval({ page, home, button, tile, target, patch, sample, photoResponse }) {
  await tile.click();
  const confirmed = await patch(() => button("Confirm current identities").click());
  assert.ok(confirmed.in_training);
  const panel = home.locator(".vlPhoto");
  await panel.getByText("Currently used for training").first().waitFor();
  const source = panel.locator(".vlSource");
  const shot = confirmed.photo_source;
  assert.match(shot.camera, /^[a-f0-9]{64}$/);
  assert.ok(shot.at >= confirmed.started && shot.at <= confirmed.seen);
  const segment = shot.segment;
  assert.ok(segment > 0 && segment <= confirmed.track_count);
  await panel.getByText("Captured at", { exact: true }).first().waitFor();
  assert.ok((await panel.innerText()).includes(shot.at.toFixed(3) + " s"));
  await source.locator("summary").press("Enter");
  assert.deepEqual(await source.locator("dd").allTextContents(), [
    String(segment), shot.camera, shot.descriptor_version, "Manually confirmed", confirmed.training_descriptor,
  ]);
  const remove = button("Delete saved photo…");
  const dialog = home.getByRole("dialog");
  await remove.press("Enter");
  await dialog.waitFor();
  assert.ok(await button("Cancel", dialog).evaluate((el) => el === document.activeElement));
  await page.keyboard.press("Escape");
  await dialog.waitFor({ state: "hidden" });
  assert.equal((await photoResponse(sample.id)).status(), 200);

  const moved = await patch(() => tile.dragTo(target));
  assert.ok(moved.previous_shell);
  assert.equal(moved.photo, "saved");
  await page.setViewportSize({ width: 720, height: 800 });
  await button("简体中文", page).click();
  assert.deepEqual(moved.photo_source, shot);
  // The moved Stint stays selected, so its open photo details stay open.
  await source.getByText("照片来源", { exact: true }).waitFor();
  await source.getByText("采集时的特征版本").waitFor();
  assert.equal(await source.getByText("训练使用的特征版本").count(), 0);
  assert.ok(await source.evaluate((el) => el.scrollWidth <= el.clientWidth));
  await button("删除已保存的照片…").click();
  await dialog.getByText("旧车壳", { exact: true }).waitFor();
  await dialog.getByText("Test Mint", { exact: true }).waitFor();
  await dialog.getByText(/归车记录、圈次和原录像均保留/).waitFor();
  assert.ok(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth));
  await button("永久删除", dialog).click();
  await home.locator(".vlTile").getByText("照片已删除").waitFor();
  await home.locator(".photoArchive > [role=status]").filter({ hasText: /已保存照片 0/ }).waitFor();
  assert.equal((await photoResponse(sample.id)).status(), 204);
  await button("English", page).click();
  await page.setViewportSize({ width: 1366, height: 768 });
  await home.locator(".vlTile").filter({ hasText: "Photo deleted" }).click();
  const undone = await patch(() => button("Undo assignment").click());
  assert.equal(undone.vehicle_id, sample.vehicle_id);
  assert.deepEqual(undone.laps, sample.laps);
  assert.equal(undone.photo, "deleted");
  assert.ok(!undone.confirmed);
  await page.reload();
  await home.getByText("Vehicle library", { exact: true }).click();
  await home.locator(".vlTile").getByText("Photo deleted").click();
  assert.equal(await remove.count(), 0);
  assert.equal(await source.count(), 0);
  await button("Car photo limit").click();
  await home.getByRole("combobox", { name: "Archive setting" }).selectOption("unlimited");
  await button("Save limit").click();
  await home.locator(".photoArchive > [role=status]").getByText("Unlimited").waitFor();
  assert.equal(await home.locator('img[src$="/' + sample.id + '"]').count(), 0);
}

export async function checkVehicleLibrary({
  page, home, button, field, read, path, photoResponse, runId,
}) {
  const libraryToggle = home.getByText("Vehicle library", { exact: true });
  await libraryToggle.waitFor();
  assert.equal(await home.locator(".vlTile, .vlHistory option").count(), 0);
  const library = () => read(path);
  const { entries } = await library();
  const sample = entries.find((e) => e.run === runId && e.can_learn);
  assert.equal(sample?.photo, "saved");
  const missing = entries.filter((e) => !e.photo);
  assert.ok(missing.length, "data-only practice has no photo candidate");
  const requested = new Set();
  const record = (request) => {
    if (request.url().includes("/photos/")) requested.add(request.url().split("/").at(-1));
  };
  page.on("request", record);
  await libraryToggle.click();
  for (const row of missing) {
    const tile = home.locator(".vlTile").nth(entries.indexOf(row));
    await tile.getByText("No photo", { exact: true }).waitFor();
    assert.equal(await home.locator('img[src$="/' + row.id + '"]').count(), 0);
    assert.ok(!requested.has(row.id));
  }
  page.off("request", record);
  assert.equal((await photoResponse(sample.id)).status(), 200);
  const tile = home
    .locator(".vlTile")
    .filter({ has: page.locator('img[src$="/' + sample.id + '"]') });
  const patch = async (action) => {
    const saved = page.waitForResponse(
      (r) =>
        r.url().endsWith("/vehicles?source=live") && r.request().method() === "PATCH",
    );
    await action();
    const result = await saved;
    assert.equal(result.status(), 200);
    return (await result.json()).entries.find((e) => e.id === sample.id);
  };
  await tile.click();
  assert.ok(
    (await patch(() => button("Confirm current identities").click())).confirmed,
  );
  const pairs = home.locator(".vlPairs");
  await pairs.getByText("Photo pairs in this session").press("Enter");
  await pairs.getByText("Same car", { exact: true }).waitFor();
  await page.setViewportSize({ width: 720, height: 800 });
  await button("简体中文", page).click();
  await pairs.getByText("同时出现的不同车辆").waitFor();
  assert.ok((await pairs.innerText()).includes("两张照片可以截自不同帧"));
  assert.ok(await pairs.evaluate((el) => el.scrollWidth <= el.clientWidth));
  await button("English", page).click();
  await page.setViewportSize({ width: 1366, height: 768 });
  assert.ok(!(await patch(() => button("Undo assignment").click())).confirmed);
  await pairs.getByText("Different cars seen together").waitFor();
  assert.deepEqual(await pairs.locator("b").allTextContents(), ["0", "0"]);
  const { target, mint } = await checkIdentityEditor({
    page, home, button, field, library,
    url: new URL("/api/" + path, page.url()).href,
  });
  // Simulate a slow pair query only. The server still commits the assignment.
  await page.route(
    "**/vehicles?source=live",
    async (route) => {
      const response = await route.fetch();
      const json = { ...(await response.json()), pairs: null };
      await route.fulfill({ response, json });
    },
    { times: 1 },
  );
  const moved = await patch(() => tile.dragTo(target));
  await home.getByText(/Photo pair counts timed out/).waitFor();
  assert.equal(await pairs.count(), 0);
  assert.equal(moved.vehicle_id, mint.id);
  assert.deepEqual(moved.laps, sample.laps);
  assert.ok(moved.confirmed);
  await checkShellChange({ page, home, button, field, target, tile, library, mint });
  const restored = await patch(() => button("Undo assignment").click());
  assert.equal(restored.vehicle_id, sample.vehicle_id);
  assert.ok(restored.can_learn && !restored.previous_shell);
  await target.getByText("Body shell 2").waitFor();
  await pairs.locator("summary").waitFor();
  assert.equal(await home.getByText(/Photo pair counts timed out/).count(), 0);
  await page.reload();
  await home.getByText("Vehicle library", { exact: true }).waitFor();
  assert.deepEqual(
    (await library()).entries.find((e) => e.id === sample.id),
    restored,
  );
  assert.equal((await library()).identities.find((c) => c.id === mint.id).shell_revision, 2);
  await libraryToggle.click();
  await checkPhotoRemoval({ page, home, button, tile, target, patch, sample, photoResponse });
  console.log("Photo scope, conflicting edits, shell change, deletion, drag, undo and reload passed.");
}
