import assert from "node:assert/strict";
import { editorHeaders } from "./manualLimits.browser.mjs";

export async function checkCarEdits(page, origin) {
  const report = page.locator("[data-analysis-desk]");
  const button = (name, scope = page) => scope.getByRole("button", { name, exact: true });
  const telemetry = page.getByLabel("Select car for telemetry").locator("option:checked");
  const dialog = page.getByRole("dialog", { name: "Rename car" });
  const opener = button("Rename car");
  const name = dialog.getByLabel("Car name", { exact: true });
  const patches = [];
  const release = Promise.withResolvers();
  await page.route("**/api/videos/*/cars/*", async (route) => {
    const request = route.request();
    const headers = editorHeaders(route);
    const { name } = request.postDataJSON();
    const id = Number(request.url().split("/").at(-1));
    patches.push([request.method(), id, name]);
    if (name === "Rejected") {
      await release.promise;
      return route.fulfill({ status: 409, headers, json: { detail: "Rename rejected" } });
    }
    return route.fulfill({ headers: { ...headers, "X-RC-Tracks": "edit-" + id + "-" + name }, json: { id, name } });
  });
  await page.goto(origin);
  await page.locator(".actRun .actOpen").first().click();
  await button("All tools", report).click();
  const id = Number(await page.getByLabel("Select car for telemetry").inputValue());
  const boxName = page.getByLabel("Name of car " + id, { exact: true });
  async function rename(next) {
    await opener.click();
    assert.equal(await name.inputValue(), await telemetry.innerText());
    await page.keyboard.insertText(next);
    assert.equal(await name.inputValue(), next);
    await button("Save name", dialog).click();
  }
  async function checkSaved(next) {
    await dialog.waitFor({ state: "hidden" });
    assert.equal(await telemetry.innerText(), next);
    await button("Cars", page.locator("nav.stepper")).click();
  }

  // An untouched box follows its saved name. A pending edit is independent.
  await rename("Ruby");
  await checkSaved("Ruby");
  assert.equal(await boxName.inputValue(), "Ruby");
  await boxName.fill("  Pending car  ");
  await boxName.press("Enter");
  assert.equal(await boxName.inputValue(), "Pending car");
  await boxName.fill("   ");
  await boxName.press("Enter");
  assert.equal(await boxName.inputValue(), "Pending car");
  await button("Stop following Pending car").waitFor();
  await button("简体中文").click();
  await button("停止追踪 Pending car").waitFor();
  assert.equal(await page.getByLabel("车名 " + id, { exact: true }).inputValue(), "Pending car");
  await button("English").click();
  await button("Stop following Pending car").waitFor();
  assert.equal(await boxName.inputValue(), "Pending car");
  await button("Analysis report").click();
  await button("All tools", report).click();
  assert.equal(await telemetry.innerText(), "Ruby");
  await opener.click();
  await dialog.getByText("This name applies only to this recording in this Run. The vehicle library, tracks and lap times stay the same.").waitFor();
  await name.fill("Discard me");
  await page.keyboard.press("Escape");
  await opener.and(page.locator(":focus")).waitFor();
  await button("简体中文").click();
  await button("修改车名").click();
  const translated = page.getByRole("dialog", { name: "修改车名" });
  await translated.getByText("仅修改本次出车这段录像中的车名。车辆库、轨迹和圈速保持不变。").waitFor();
  const alias = translated.getByPlaceholder("车手、车号或昵称");
  assert.equal(await alias.inputValue(), "Ruby");
  await alias.fill("");
  await translated.getByText("请输入 1 到 40 个字符的单行车名。").waitFor();
  await page.keyboard.press("Escape");
  await button("修改车名").and(page.locator(":focus")).waitFor();
  await button("English").click();
  try {
    await opener.click();
    await name.fill("Rejected");
    await dialog.locator("form").evaluate((form) => {
      form.requestSubmit();
      form.requestSubmit();
    });
    await button("Cancel", dialog).and(page.locator(":disabled")).waitFor();
    await page.keyboard.press("Escape");
    assert.ok(await button("Cancel", dialog).isDisabled());
  } finally {
    release.resolve();
  }
  await dialog.getByText("Rename rejected", { exact: true }).waitFor();
  assert.equal(await name.inputValue(), "Rejected");
  assert.equal(await telemetry.innerText(), "Ruby");
  await button("Cancel", dialog).click();
  await opener.and(page.locator(":focus")).waitFor();
  await rename("Azure");
  await checkSaved("Azure");
  assert.equal(await boxName.inputValue(), "Pending car");
  assert.deepEqual(patches, ["Ruby", "Rejected", "Azure"].map((value) => ["PATCH", id, value]));
  console.log("Saved renames update untouched boxes and preserve draft names across a failed save.");
}

export async function checkCarFocus(page, origin) {
  const button = (name, scope = page) => scope.getByRole("button", { name, exact: true });
  const report = page.locator("[data-analysis-desk]");
  const cars = button("Cars", page.locator("nav.stepper"));
  const telemetry = page.getByLabel("Select car for telemetry");
  const highlighted = page.locator('.rp-overlay g[opacity="1"] text');
  let submitted;
  // Add a second selectable car without changing the fixture used by other pages.
  await page.route("**/api/videos/*/{editor,results}", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    const result = response.url().endsWith("/editor") ? json.result : json;
    const [first] = result.cars;
    if (submitted) first.name = "New first";
    const id = first.id + 1;
    result.cars.push({ ...first, id, name: "Second", bbox: [250, 70, 10, 10] });
    if (result.chrono) result.chrono.cars[id] = result.chrono.cars[first.id];
    await route.fulfill({ response, json });
  });
  const review = async () => {
    await button("Analysis report").click();
    await button("All tools", report).click();
  };
  await page.goto(origin);
  await page.locator(".actRun .actOpen").first().click();
  await button("All tools", report).click();
  const first = await telemetry.locator("option").first().innerText();
  const [second] = await telemetry.selectOption({ label: "Second" });
  await cars.click();
  await button("Redraw box for " + first).click();
  await page.keyboard.press("Escape");
  assert.equal(await highlighted.textContent(), first);
  await review();
  assert.equal(await telemetry.inputValue(), second);
  await telemetry.selectOption({ label: first });
  await telemetry.selectOption(second);
  await cars.click();
  assert.equal(await highlighted.textContent(), first);

  await button("Stop following Second").click();
  await review();
  assert.equal(await telemetry.inputValue(), second);
  await cars.click();
  await button("Stop following " + first).click();
  await button("Add manually").click();
  await button("Use the cars from last time").click();
  await button("Add manually").waitFor();
  assert.equal(await page.locator(".cp-remove").count(), 2);
  assert.equal(await highlighted.textContent(), first);
  await review();
  assert.equal(await telemetry.inputValue(), second);
  console.log("Report focus survived draft redraw, removal and restoring boxes during manual entry.");

  await page.route("**/api/videos/*/track", (route) => {
    const headers = editorHeaders(route);
    const body = route.request().postDataJSON();
    assert.equal(body.keep_prefix, false);
    assert.deepEqual(body.cars.map((car) => Object.keys(car).sort()), [
      ["bbox", "id", "name"], ["bbox", "id", "name"],
    ]);
    submitted = { id: "car-edit", video_id: headers["x-rc-source"], progress: 0, status: "queued" };
    return route.fulfill({ headers, json: submitted });
  });
  await page.route("**/api/jobs/car-edit", (route) =>
    route.fulfill({ json: { ...submitted, status: "done", progress: 1 } }));
  await cars.click();
  page.once("dialog", (dialog) => dialog.accept());
  await button("Follow 2 cars").click();
  await button("All tools", report).click();
  assert.equal(await telemetry.locator("option:checked").innerText(), "New first");
  await cars.click();
  assert.equal(await highlighted.textContent(), "New first");
  assert.equal(await page.locator(".cp-remove").count(), 2);
  console.log("A completed job reset telemetry and draft boxes to the new report.");
}
