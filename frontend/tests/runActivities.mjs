import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { chromium } from "playwright-core";

const origin = process.argv[2];
assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);
const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage({
    viewport: { width: 1366, height: 768 },
  });
  const errors = [];
  const expectedFailures = [];
  async function failProbe(route) {
    expectedFailures.push(route.request().url());
    await route.fulfill({ status: 503, json: { detail: "Busy" } });
  }
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() !== "error") return;
    const index = expectedFailures.indexOf(message.location().url);
    if (
      index >= 0 &&
      message.text().includes("Failed to load resource") &&
      message.text().includes("503")
    ) {
      expectedFailures.splice(index, 1);
      return;
    }
    errors.push(message.text() + " " + message.location().url);
  });
  const frame = page.frameLocator("iframe").first();
  const home = page.locator("section.activities");
  const button = (name, scope = home) =>
    scope.getByRole("button", { name, exact: true });
  const field = (name) => home.getByLabel(name, { exact: true });
  const select = (name) => home.getByRole("combobox", { name, exact: true });
  const run = (name) => home.locator(".actRun").filter({ hasText: name });
  const heading = (name) => home.getByRole("heading", { name, exact: true });
  async function read(path) {
    const response = await page.request.get(origin + "/api/" + path);
    assert.equal(response.status(), 200);
    return response.json();
  }
  const opened = [];
  const legacy = [];
  const calibrationWrites = [];
  page.on("request", (req) => {
    if (new URL(req.url()).pathname.includes("/sessions"))
      legacy.push(req.url());
    if (req.url() === origin + "/api/videos") opened.push(req.url());
    if (req.method() === "PUT" && req.url().includes("/calibration"))
      calibrationWrites.push(req.url());
    if (req.url().startsWith(origin + "/api/videos/")) opened.push(req.url());
  });
  async function measure(id) {
    const response = await page.request.post(
      origin + "/api/videos/" + id + "/track",
      {
        data: {
          frame: 0,
          end_frame: 45,
          bidirectional: false,
          device: "cpu",
          cars: [{ id: 7, name: "Amber", bbox: [101, 36, 14, 14] }],
        },
      },
    );
    assert.ok(response.ok(), await response.text());
    const job = await response.json();
    for (let n = 0; n < 300; n++) {
      const next = await read("jobs/" + job.id);
      if (next.status === "done") return;
      assert.ok(
        ["running", "queued"].includes(next.status),
        JSON.stringify(next),
      );
      await page.waitForTimeout(100);
    }
    assert.fail("Tracking did not finish");
  }
  async function expectHome() {
    await button("New session").waitFor();
    assert.equal(await page.locator("iframe").count(), 0);
  }
  async function createSession(name) {
    await button("New session").click();
    await field("Session name").fill(name);
    await field("Date").fill("2026-12-17");
    await button("Create session").click();
    await heading(name).waitFor();
  }
  async function linkRecording(name, clipped = false) {
    await button("New run").click();
    await field("Run name").fill(name);
    await button("Create run").click();
    await button("Link video", run(name)).click();
    await select("Recording").selectOption({ label: "Oval.avi" });
    if (clipped) {
      await field("First frame").fill("100");
      await field("Last frame").fill("50");
      assert.ok(await button("Add source").isDisabled());
      await field("Last frame").fill("200");
    }
    await button("Add source").click();
    await button("Open run", run(name)).waitFor();
  }

  // A slow desktop service must not decide whether the action exists.
  let unavailable = true;
  let probes = 0;
  await page.route("**/api/live", async (route) => {
    probes++;
    if (unavailable) await failProbe(route);
    else await route.continue();
  });
  await page.route("**/api/me", (route) =>
    route.fulfill({
      json: { username: "local", desktop: false, rf_detr: false },
    }),
  );
  await page.goto(origin);
  await expectHome();
  assert.equal(await button("Live camera").count(), 0);
  assert.equal(probes, 0);
  await page.unroute("**/api/me");
  await page.reload();
  await expectHome();
  const retrying = home.getByText("Camera service unavailable. Retrying…", {
    exact: true,
  });
  await retrying.waitFor();
  await button("Live camera").click();
  await field("Session name").waitFor();
  await button("Cancel").click();
  unavailable = false;
  await retrying.waitFor({ state: "detached" });
  assert.ok(probes >= 2);
  await page.unroute("**/api/live");
  assert.deepEqual(opened, []);
  await heading("Start your first session").waitFor();
  assert.equal(await button("Saved reports").count(), 0);
  assert.equal(await button("Recordings").count(), 0);
  await createSession("Practice");
  const [empty] = await read("activities");
  assert.equal(empty.event_id, null);
  assert.deepEqual(empty.runs, []);

  await linkRecording("Warmup");
  const warmup = (await read("activities"))[0].runs[0].sources[0];
  assert.equal(warmup.tracked, false);
  await measure(warmup.id);
  await page.reload();
  await button("Open report", run("Warmup")).waitFor();
  await button("Track library").click();
  await field("Track name").fill("A Track");
  await button("Create track").click();
  await field("Layout name").fill("Oval");
  await button("Add layout").click();
  await select("Reference run").selectOption({ value: warmup.id });
  await button("Review outline").click();
  await button("Publish revision").click();
  await home.getByRole("img", { name: "Track limits" }).waitFor();

  await button("Sessions").click();
  await button("Edit session").click();
  await field("Session name").fill("Thursday Practice");
  await select("Track map").selectOption({ label: "A Track / Oval / v1" });
  await select("Event").selectOption("new");
  await field("Event name").fill("Club night");
  await button("Create event").click();
  await button("Save changes").click();
  await heading("Thursday Practice").waitFor();
  await home.getByText("Club night", { exact: true }).waitFor();
  await button("Rename event").click();
  await field("Event name").fill("Thursday Club");
  await button("Save changes").click();
  await home.getByText("Thursday Club", { exact: true }).waitFor();

  await linkRecording("Test tires", true);
  const assets = run("Test tires").locator("details");
  assert.ok(!(await assets.locator(".actSource").isVisible()));
  await assets.locator("summary").click();
  await assets.getByText("F100 … F200").waitFor();
  await button("Move run up", run("Test tires")).click();
  await button("Move run up", run("Warmup")).waitFor();
  assert.equal((await read("activities"))[0].runs[0].name, "Test tires");
  await button("Move run up", run("Warmup")).click();
  await button("Move run up", run("Test tires")).waitFor();
  const [activity] = await read("activities");
  const [event] = await read("events");
  assert.equal(activity.id, empty.id);
  assert.equal(activity.event_id, event.id);
  assert.equal(activity.date, "2026-12-17");
  assert.equal(activity.track_name, "A Track");
  assert.ok(activity.track_revision_id);
  const [full, clip] = activity.runs.map((item) => item.sources[0]);
  assert.equal(full.asset_id, clip.asset_id);
  assert.notEqual(full.id, clip.id);
  assert.equal(full.tracked, true);
  assert.equal(clip.tracked, false);
  await button("Identify track").click();
  await select("Recording to identify").selectOption(clip.id);
  await home.locator(".trackMatch polygon").first().waitFor();
  await button("Confirm match").click();
  await home.getByText("Camera match confirmed", { exact: true }).waitFor();
  await button("Close matching").click();
  const reviewed = await read(
    "track-library/registrations/" +
      [activity.id, activity.track_revision_id, clip.id].join("/"),
  );
  assert.match(reviewed.saved.method, /^reviewed_(features|outline)$/);
  assert.ok(Math.abs(reviewed.saved.alignment.scale_ratio - 1) < 0.01);
  assert.deepEqual((await read("activities"))[0], activity);
  console.log(
    "Reviewed layout match left the Session and recording untouched.",
  );
  assert.deepEqual([clip.start_frame, clip.end_frame], [100, 200]);

  await button("Track library").click();
  await select("Reference run").selectOption({ value: full.id });
  await button("Review outline").click();
  await button("Publish revision").click();
  await home.getByText("v2", { exact: true }).waitFor();
  const [venue] = await read("track-library");
  const versions = venue.layouts[0].revisions;
  assert.equal(versions[1].video_id, full.id);
  assert.equal(activity.track_revision_id, versions[0].id);
  await button("Edit map").first().click();
  await button("Insert corner").click();
  await button("Remove corner").click();
  await button("Cancel").click();
  assert.deepEqual((await read("track-library"))[0], venue);
  await button("Draw map").click();
  await button("Add exclusion").click();
  await field("X (m)").fill("1");
  await button("Publish revision").click();
  await home.getByText("v3", { exact: true }).waitFor();
  await button("Edit map").last().click();
  await field("Tile spacing (m)").fill("0.5");
  await button("Publish revision").click();
  await home.getByText("v4", { exact: true }).waitFor();
  const history = (await read("track-library"))[0].layouts[0].revisions;
  assert.deepEqual(history.slice(0, 2), versions);
  assert.equal(history[2].tile_size_m, null);
  assert.equal(history[2].holes[0][0][0], 1);
  assert.equal(history[3].base_revision_id, history[2].id);
  assert.equal(history[3].tile_size_m, 0.5);
  assert.equal((await read("activities"))[0].track_revision_id, versions[0].id);
  await button("Sessions").click();

  await button("Align camera").click();
  const views = home.locator(".alignmentViews svg");
  await views.first().locator("image").waitFor();
  const registration =
    "track-library/registrations/" +
    [activity.id, versions[0].id, full.id].join("/");
  const clickMetres = async (svg, x, y) => {
    const position = await svg.evaluate(
      (node, [x, y]) => {
        const p = new DOMPoint(x, y).matrixTransform(node.getScreenCTM());
        const rect = node.getBoundingClientRect();
        return { x: p.x - rect.left, y: p.y - rect.top };
      },
      [x, y],
    );
    await svg.click({ position });
  };
  for (const [x, y] of [
    [8, 14],
    [12, 14],
    [12, 16],
    [8, 16],
  ]) {
    await clickMetres(views.first(), x, y);
    await home.getByText("Select on the map", { exact: true }).waitFor();
    await clickMetres(views.last(), x, y);
  }
  await button("Preview alignment").click();
  await home.locator(".alignmentOverlay path").waitFor();
  assert.equal((await read(registration)).saved, null);
  await button("Undo pair").click();
  assert.equal(await button("Confirm alignment").count(), 0);
  await clickMetres(views.first(), 8, 16);
  await clickMetres(views.last(), 8, 16);
  await button("Preview alignment").click();
  await button("Confirm alignment").click();
  await home.getByText("Manual alignment saved", { exact: true }).waitFor();
  const alignment = (await read(registration)).saved;
  assert.ok(alignment.alignment.check_errors_m[0] < 0.08);
  await button("Close alignment").click();
  await button("Align camera").click();
  await home.getByText("Manual alignment saved", { exact: true }).waitFor();
  await button("简体中文", page).click();
  await home.getByText("独立检验误差", { exact: true }).waitFor();
  for (const width of [390, 768, 1366]) {
    await page.setViewportSize({ width, height: 768 });
    for (const view of await views.all()) {
      const box = await view.boundingBox();
      assert.ok(
        box && box.width > 160 && box.x >= 0 && box.x + box.width <= width,
      );
    }
  }
  await button("关闭配准").click();
  await button("English", page).click();

  const [result] = await Promise.all([
    page.waitForResponse(
      (r) => r.url() === origin + "/api/videos/" + full.id + "/results",
    ),
    button("Open report", run("Warmup")).click(),
  ]);
  assert.equal((await result.json()).cars[0].samples.length, 46);
  await home.waitFor({ state: "hidden" });
  assert.equal(
    await frame.locator("#ctx > select option:checked").innerText(),
    "Thursday Practice / Warmup",
  );
  const switcher = frame.getByRole("combobox", { name: "Run", exact: true });
  assert.deepEqual(await switcher.locator("option").allTextContents(), [
    "Thursday Practice / Warmup",
    "Thursday Practice / Test tires",
  ]);
  assert.equal(await button("Save report", frame).count(), 0);
  await switcher.selectOption("1");
  await button("Back to runs", page).waitFor();
  await button("简体中文", page).click();
  const back = button("返回出车记录", page);
  await back.waitFor();
  for (const width of [1366, 540, 390]) {
    await page.setViewportSize({ width, height: 768 });
    const box = await back.boundingBox();
    assert.ok(
      box && box.height >= 40 && box.x >= 0 && box.x + box.width <= width,
    );
  }
  await back.click();
  await heading("Thursday Practice").waitFor();
  await page.setViewportSize({ width: 1366, height: 768 });
  await button("English", page).click();

  await button("Open report", run("Warmup")).click();
  await button("Back to runs", frame).click();
  await expectHome();
  await createSession("Race");
  assert.equal(await home.locator(".actRun").count(), 0);
  await button("New run").click();
  await button("Create run").click();
  await run("Run 1").waitFor();
  opened.length = 0;
  await page.reload();
  await expectHome();
  assert.deepEqual(opened, []);
  await field("Find a session or track").fill("Thursday Club");
  assert.equal(await home.locator(".actPick").count(), 1);
  await field("Find a session or track").fill("");
  await home
    .locator(".actPick")
    .filter({ hasText: "Thursday Practice" })
    .click();
  await heading("Thursday Practice").waitFor();
  await home.getByText("A Track / Oval / v1", { exact: true }).waitFor();
  assert.equal(await home.locator(".actRun").count(), 2);
  await button("简体中文", page).click();
  await button("新建出车").waitFor();
  for (const width of [1080, 1366, 1440, 2560, 390]) {
    await page.setViewportSize({ width, height: 800 });
    assert.ok(
      await page.evaluate(() => document.body.scrollWidth <= innerWidth),
    );
  }
  await select("选择场次").selectOption({ index: 0 });
  await heading("Race").waitFor();
  await page.setViewportSize({ width: 1366, height: 768 });
  await home.locator(".actPick").filter({ hasText: "Race" }).click();
  await heading("Race").waitFor();
  await run("Run 1").waitFor();
  await button("新建出车").click();
  await field("出车名称").fill("   ");
  await button("创建出车").click();
  await run("Run 2").waitFor();
  assert.equal(await home.locator(".actRun").count(), 2);
  await button("English", page).click();
  await button("New session").waitFor();
  for (const last of ["", "150"]) {
    await button("Link video", run("Run 1")).click();
    await select("Recording").selectOption({ label: "Oval.avi" });
    if (last) await field("Last frame").fill(last);
    await button("Add source").click();
    await run("Run 1").waitFor();
  }
  await run("Run 1").locator(".actSource").nth(1).waitFor();
  const race = (await read("activities")).find((s) => s.name === "Race");
  assert.ok(race.runs[0].sources.every((s) => !s.tracked));
  await measure(race.runs[0].sources[0].id);
  await page.reload();
  await home.locator(".actPick").filter({ hasText: "Race" }).click();
  await button("Open report", run("Run 1")).click();
  await switcher.waitFor();
  assert.deepEqual(await switcher.locator("option").allTextContents(), [
    "Race / Run 1 / 1 · Oval.avi",
    "Race / Run 1 / 2 · Oval.avi",
  ]);
  await button("Back to runs", frame).click();
  await heading("Race").waitFor();

  // A drop inside the source form stays in the selected Run.
  await home
    .locator(".actPick")
    .filter({ hasText: "Thursday Practice" })
    .click();
  await button("Open run", run("Test tires")).click();
  await home.waitFor({ state: "hidden" });
  await button("Back to runs", page).click();
  await heading("Thursday Practice").waitFor();
  assert.deepEqual(calibrationWrites, []);
  const path = join(
    process.env.RC_STUDIO_DATA,
    "users",
    "local",
    "videos",
    "Oval.avi",
  );
  async function drop(target) {
    const dataTransfer = await page.evaluateHandle(
      (base64) => {
        const transfer = new DataTransfer();
        const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
        transfer.items.add(
          new File([bytes], "Oval.avi", { type: "video/avi" }),
        );
        return transfer;
      },
      (await readFile(path)).toString("base64"),
    );
    await target.dispatchEvent("dragover", { dataTransfer });
    await target.dispatchEvent("drop", { dataTransfer });
    await dataTransfer.dispose();
  }
  await button("Link video", run("Test tires")).click();
  await drop(home.locator(".actDrop"));
  await button("Add source").click();
  await run("Test tires").locator(".actSource").nth(1).waitFor();
  const saved = await read("activities");
  assert.equal(saved.length, 2);
  const changed = saved.find((s) => s.id === activity.id);
  assert.deepEqual(changed.runs[0], activity.runs[0]);
  assert.deepEqual(changed.runs[1].sources[0], clip);
  assert.notEqual(changed.runs[1].sources[1].asset_id, clip.asset_id);
  assert.equal(changed.runs[1].sources[1].tracked, false);

  await drop(home.locator(".sessionRail"));
  await button("Back to runs", page).waitFor();
  assert.equal(
    await page.locator(".editorName").innerText(),
    "Session 3 / Run 1",
  );
  await button("Back to runs", page).click();
  await heading("Session 3").waitFor();
  const [created, ...prior] = await read("activities");
  assert.deepEqual(prior, saved);
  assert.equal(created.runs.length, 1);
  assert.equal(created.runs[0].sources.length, 1);
  const [source] = created.runs[0].sources;
  assert.notEqual(source.id, source.asset_id);
  assert.ok(opened.includes(origin + "/api/videos/" + source.id));
  assert.ok(!opened.includes(origin + "/api/videos/" + source.asset_id));
  await page.reload();
  await heading("Session 3").waitFor();
  const writes = [];
  const activityPath = "activities/" + created.id;
  const importPath = origin + "/api/" + activityPath + "/runs/import";
  page.on("request", (req) => {
    if (
      req.method() === "POST" &&
      req.url().startsWith(origin + "/api/activities")
    )
      writes.push(req.url());
  });
  let previous = created;
  for (const n of [2, 3]) {
    if (n === 2) {
      await drop(home.locator(".actMain"));
    } else {
      const [picker] = await Promise.all([
        page.waitForEvent("filechooser"),
        button("Add run from video").click(),
      ]);
      await picker.setFiles(path);
    }
    await button("Back to runs", page).waitFor();
    assert.equal(
      await page.locator(".editorName").innerText(),
      "Session 3 / Run " + n,
    );
    assert.deepEqual(writes.splice(0), [importPath]);
    const current = await read(activityPath);
    assert.equal(current.version, previous.version + 1);
    assert.deepEqual(current.runs.slice(0, -1), previous.runs);
    const added = current.runs.at(-1);
    assert.equal(added.sources.length, 1);
    const [linked] = added.sources;
    assert.notEqual(linked.id, linked.asset_id);
    assert.ok(opened.includes(origin + "/api/videos/" + linked.id));
    await button("Back to runs", page).click();
    await heading("Session 3").waitFor();
    previous = current;
  }
  assert.deepEqual(await read("activities"), [previous, ...prior]);
  assert.deepEqual(errors, []);

  // A concurrent edit must leave the user in the Session without an empty Run.
  const edit = await page.request.put(origin + "/api/" + activityPath, {
    data: {
      name: created.name,
      date: created.date,
      version: previous.version,
      notes: "Another writer",
    },
  });
  assert.equal(edit.status(), 200);
  const conflict = page.waitForResponse(importPath);
  await drop(home.locator(".actMain"));
  assert.equal((await conflict).status(), 409);
  await home.getByRole("alert").waitFor();
  await expectHome();
  assert.deepEqual(writes, [importPath]);
  assert.deepEqual(await read(activityPath), await edit.json());
  await page.reload();
  await heading("Session 3").waitFor();
  assert.equal(await home.locator(".actRun").count(), 3);
  const dialog = home.getByRole("dialog");
  const beforeTrash = await read(activityPath);
  await button("Delete run", run("Run 2")).click();
  await dialog.getByText("Delete run?", { exact: true }).waitFor();
  await page.keyboard.press("Escape");
  await dialog.waitFor({ state: "hidden" });
  await button("Delete session").click();
  await button("Cancel", dialog).click();
  assert.deepEqual(await read(activityPath), beforeTrash);
  assert.deepEqual(await read("activity-trash"), []);
  await button("Delete run", run("Run 2")).click();
  await button("Move to Trash", dialog).click();
  await button("Undo").waitFor();
  assert.equal(await home.locator(".actRun").count(), 2);
  assert.equal(await run("Run 2").count(), 0);
  await button("Undo").click();
  await run("Run 2").waitFor();
  assert.deepEqual((await read(activityPath)).runs, beforeTrash.runs);

  await button("简体中文", page).click();
  await page.setViewportSize({ width: 390, height: 800 });
  await button("删除出车", run("Run 2")).click();
  await dialog.getByText("删除这次出车？", { exact: true }).waitFor();
  await button("移到回收站", dialog).click();
  await button("撤销").waitFor();
  await button("删除场次").click();
  await dialog.getByText("删除这个场次？", { exact: true }).waitFor();
  await button("移到回收站", dialog).click();
  await heading("Session 3").waitFor({ state: "hidden" });
  assert.deepEqual(await read("activities"), prior);
  await page.reload();
  await button("回收站").click();
  const child = dialog.locator("li").filter({ hasText: "Run 2" });
  await child.getByText("请先恢复所属场次。").waitFor();
  assert.ok(await button("恢复", child).isDisabled());
  assert.ok(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth));
  assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  await button("恢复", dialog).first().click();
  await heading("Session 3").waitFor();
  assert.equal(await home.locator(".actRun").count(), 2);
  await button("回收站").click();
  await button("恢复", child).click();
  await run("Run 2").waitFor();
  assert.deepEqual((await read(activityPath)).runs, beforeTrash.runs);
  await button("English", page).click();
  await button("Trash").click();
  await dialog.getByText("Trash is empty.").waitFor();
  await button("Close", dialog).click();
  await page.setViewportSize({ width: 1366, height: 768 });
  // The last Session must remain recoverable from the empty workspace.
  for (const activity of [beforeTrash, ...prior]) {
    await heading(activity.name).waitFor();
    await button("Delete session").click();
    await button("Move to Trash", dialog).click();
    await heading(activity.name).waitFor({ state: "hidden" });
  }
  await page.reload();
  await button("Trash").click();
  await button(
    "Restore",
    dialog.locator("li").filter({ hasText: "Thursday Practice" }),
  ).click();
  await heading("Thursday Practice").waitFor();
  await button("Open report", run("Warmup")).waitFor();
  assert.deepEqual(
    (await read("activities"))[0].runs,
    prior.find((s) => s.name === "Thursday Practice").runs,
  );
  await createSession("Camera practice");
  let statusAttempts = 0;
  let deviceAttempts = 0;
  await page.route("**/api/live", async (route) => {
    if (++statusAttempts === 1) await failProbe(route);
    else await route.continue();
  });
  await page.route("**/api/live/devices", async (route) => {
    if (++deviceAttempts === 1) await failProbe(route);
    else await route.continue();
  });
  await button("Live camera").click();
  await retrying.waitFor();
  await home
    .getByText("Could not list cameras. Retrying…", { exact: true })
    .waitFor();
  const camera = select("Windows camera");
  await camera.locator("option").nth(2).waitFor({ state: "attached" });
  assert.equal(statusAttempts, 2);
  assert.equal(deviceAttempts, 2);
  await page.unroute("**/api/live");
  await page.unroute("**/api/live/devices");
  console.log("Desktop camera action and automatic recovery passed.");
  assert.equal((await read("live")).state, "off");
  const picture = home.locator(".livePicture canvas");
  async function expectMovingPreview(label = "Live preview") {
    await home.getByText(label, { exact: true }).waitFor();
    await picture.waitFor();
    // Compare a small downsample of the rendered picture with a later one.
    await picture.evaluate(async (canvas) => {
      const copy = document.createElement("canvas");
      copy.width = 160;
      copy.height = 90;
      const ctx = copy.getContext("2d", { willReadFrequently: true });
      const end = performance.now() + 8000;
      let first;
      while (performance.now() < end) {
        ctx.drawImage(canvas, 0, 0, 160, 90);
        const pixels = ctx.getImageData(0, 0, 160, 90).data;
        if (pixels[3] === 255) {
          if (first && pixels.some((v, i) => Math.abs(v - first[i]) > 40))
            return;
          first ??= pixels;
        }
        await new Promise((resolve) => setTimeout(resolve, 100));
      }
      throw new Error("Live preview never advanced");
    });
    assert.equal((await read("live")).tracking, false);
  }
  assert.equal(await select("Timing mode").inputValue(), "data");
  assert.ok(await button("Open camera").isDisabled());
  await select("Timing mode").selectOption("");
  await camera.selectOption({ label: "2 · Track camera" });
  await button("Refresh").click();
  await button("Open camera").click();
  await expectMovingPreview();
  await page.reload();
  await expectMovingPreview();
  // The oval has no tiles. Exercise the map and loss states separately from
  // the real failed scan and manual fallback below.
  let track = {
    state: "ready",
    id: "fixture",
    width: 640,
    height: 360,
    ppm: 60,
    finish: [],
    positions: {},
  };
  const previewCapture = (await read("live")).capture_id;
  assert.ok(previewCapture);
  await page.route("**/api/live/track/fixture", async (route) => {
    const response = await page.request.get(origin + "/api/live/frame", {
      headers: { "X-Live-Capture": previewCapture },
    });
    await route.fulfill({ response });
  });
  await page.route("**/api/live", async (route) => {
    const response = await route.fetch();
    await route.fulfill({
      response,
      json: { ...(await response.json()), track },
    });
  });
  await home.locator(".liveMetric image").waitFor();
  await expectMovingPreview();
  const map = home.locator(".liveMetric > svg");
  const marks = [];
  await page.route("**/api/live/marks?*", async (route) => {
    const request = route.request();
    assert.equal(request.headers()["x-live-capture"], previewCapture);
    marks.push([new URL(request.url()).searchParams, request.postDataJSON()]);
    const response = await page.request.get(origin + "/api/live");
    await route.fulfill({
      response,
      json: { ...(await response.json()), track },
    });
  });
  await button("Finish line").click();
  await home.locator(".livePicture svg").click();
  await map.evaluate((el) => {
    el.style.width = "240px";
    el.style.height = "240px";
  });
  await map.click({ position: { x: 120, y: 10 } });
  const anchor = map.locator("circle.livePoint");
  assert.equal(await anchor.count(), 0);
  const pick = async (x, y) => {
    const point = await map.evaluate(
      (el, [x, y]) => {
        const p = new DOMPoint(x, y).matrixTransform(el.getScreenCTM());
        return [p.x, p.y];
      },
      [x, y],
    );
    await page.mouse.click(...point);
  };
  await pick(160, 90);
  await anchor.waitFor();
  await home.locator(".liveMetric button").click();
  await anchor.waitFor({ state: "detached" });
  assert.equal(marks.length, 0);
  await pick(160, 90);
  await anchor.waitFor();
  const finishSaved = page.waitForResponse((r) =>
    r.url().includes("/api/live/marks?"),
  );
  await pick(320, 180);
  await finishSaved;
  assert.equal(marks.length, 1);
  const [[params, body]] = marks;
  assert.equal(params.get("track_id"), "fixture");
  assert.equal(params.get("finish_space"), "overhead");
  assert.equal(body.finish.length, 2);
  body.finish.flat().forEach((v, i) => {
    assert.ok(Math.abs(v - [160, 90, 320, 180][i]) < 3);
  });
  await page.unroute("**/api/live/marks?*");
  track = { state: "lost" };
  await home.getByText(/Track lost or changed/).waitFor();
  assert.equal(await home.locator(".liveMetric").count(), 0);
  await button("Detect track again").waitFor();
  await page.unroute("**/api/live");
  await page.unroute("**/api/live/track/fixture");
  await button("Close").click();
  await heading("Camera practice").waitFor();
  assert.equal((await read("live")).state, "off");
  assert.equal(
    (await read("activities")).find((s) => s.name === "Camera practice").runs
      .length,
    0,
  );
  await button("Live camera").click();
  await camera.selectOption({ label: "2 · Track camera" });
  await select("Timing mode").selectOption("");
  await button("Open camera").click();
  await expectMovingPreview();
  await button("Start recording").click();
  await home.getByText("Recording video", { exact: true }).waitFor();
  const capture = await read("live");
  assert.notEqual(previewCapture, capture.capture_id);
  const lateClose = await page.request.post(origin + "/api/live/stop", {
    headers: { "X-Live-Capture": previewCapture },
    data: { save: false },
  });
  assert.equal(lateClose.status(), 409);
  assert.equal((await read("live")).capture_id, capture.capture_id);
  assert.equal(capture.device, "Track camera");
  assert.equal(capture.port, 0);
  await button("Finish line").click();
  const overlay = home.locator(".livePicture svg");
  const box = await overlay.boundingBox();
  for (const height of [0.05, 0.32]) {
    await overlay.click({
      position: { x: box.width / 2, y: box.height * height },
    });
  }
  await button("Select cars").click();
  await button("Select cars").click();
  await page.reload();
  await home.locator(".livePicture canvas").waitFor();
  await button("简体中文", page).click();
  // A slow save response must not leave the preview requesting retired frames.
  await page.route("**/api/live/stop", async (route) => {
    const response = await route.fetch();
    await page.waitForTimeout(500);
    await route.fulfill({ response });
  });
  await button("停止并保存出车").click();
  await run("Run 1").waitFor();
  assert.equal((await read("live")).state, "off");
  await button("实时相机").click();
  await select("Windows 摄像头").waitFor();
  await button("关闭").click();
  await button("English", page).click();
  await button("Open run", run("Run 1")).waitFor();
  await button("Live camera").click();
  await camera.locator("option").nth(2).waitFor({ state: "attached" });
  await camera.selectOption({ label: "2 · Track camera" });
  assert.equal(await select("Timing mode").inputValue(), "data");
  assert.equal(await select("Vehicles to time").inputValue(), "all");
  await select("Timing mode").selectOption("continuous");
  await home.getByText(/Video starts with timing/).waitFor();
  await select("Timing mode").selectOption("data");
  await select("Vehicles to time").selectOption("selected");
  assert.ok(await button("Open camera").isDisabled());
  await field("Do not show again").check();
  await button("I understand, continue").click();
  await button("Open camera").click();
  await expectMovingPreview();
  await home.getByText(/Secure the camera/).waitFor();
  assert.equal((await read("live")).phase, "preview");
  assert.equal(await button("Lap Analysis").count(), 0);
  assert.equal(await button("Start recording").count(), 0);
  await overlay.waitFor();
  // Choosing the camera alignment alone must leave the line editor available.
  const reviewCapture = (await read("live")).capture_id;
  const view = {
    state: "ready",
    id: "review",
    reviewed: false,
    width: 640,
    height: 360,
    ppm: 60,
    finish: [],
    positions: {},
  };
  await page.route("**/api/live/track/review", async (route) => {
    const response = await page.request.get(origin + "/api/live/frame", {
      headers: { "X-Live-Capture": reviewCapture },
    });
    await route.fulfill({ response });
  });
  await page.route("**/api/live/matches/review", async (route) => {
    const request = route.request();
    assert.equal(request.headers()["x-live-capture"], reviewCapture);
    if (request.method() === "POST") {
      assert.equal(request.postDataJSON().action, "align");
      view.reviewed = true;
      await route.fulfill({ json: {} });
      return;
    }
    await route.fulfill({
      json: {
        token: "proposal",
        total: 1,
        status: "review",
        outer: [],
        holes: [],
        bird: { ...view, image: "/api/live/track/review", maskOrigin: [0, 0] },
        candidates: [
          {
            id: "floor",
            finish: [
              [2, 2],
              [3, 2],
            ],
            rings: [],
            pairs: [],
            unmatched: [],
          },
        ],
      },
    });
  });
  await page.route("**/api/live", async (route) => {
    const response = await route.fetch();
    await route.fulfill({
      response,
      json: {
        ...(await response.json()),
        phase: "finish",
        track: view,
        area: [
          [0, 0],
          [600, 0],
          [600, 350],
        ],
      },
    });
  });
  await home.getByText("Review track match", { exact: true }).waitFor();
  assert.equal(await button("Finish line").count(), 0);
  await button("Confirm and draw a new line").click();
  await home.locator(".trackMatch").waitFor({ state: "detached" });
  await button("Finish line").waitFor();
  assert.ok(view.reviewed);
  await page.unroute("**/api/live");
  await page.unroute("**/api/live/matches/review");
  await page.unroute("**/api/live/track/review");
  await home.getByText(/Secure the camera/).waitFor();
  await page.route("**/api/live", async (route) => {
    const response = await route.fetch();
    await route.fulfill({
      response,
      json: { ...(await response.json()), has_saved_finish: true },
    });
  });
  const reuse = field("Reuse saved finish if the view matches");
  await reuse.waitFor();
  assert.ok(await reuse.isChecked());
  await reuse.uncheck();
  const detection = page.waitForRequest("**/api/live/track?reuse_finish=false");
  await button("Start track detection").click();
  await detection;
  await page.unroute("**/api/live");
  await home.getByText(/No reliable tile grid found/).waitFor();
  await button("Detect track again").waitFor();
  await expectMovingPreview("Manual setup");
  async function markOval() {
    await button("Track area").click();
    const area = await overlay.boundingBox();
    for (const [x, y] of [
      [0.01, 0.01],
      [0.99, 0.01],
      [0.99, 0.99],
      [0.01, 0.99],
    ]) {
      await overlay.click({
        position: { x: area.width * x, y: area.height * y },
      });
    }
    await button("Save area").click();
    assert.equal(await button("Find cars").count(), 0);
    await button("Finish line").click();
    for (const height of [0.05, 0.32]) {
      await overlay.click({
        position: { x: area.width / 2, y: area.height * height },
      });
    }
  }
  await markOval();
  const candidate = overlay.locator(".liveChoice rect").first();
  await candidate.waitFor();
  const waiting = await read("live");
  assert.equal(waiting.phase, "waiting");
  await home.getByText("Ready for cars", { exact: true }).waitFor();
  assert.equal(waiting.selected_only, true);
  assert.deepEqual(waiting.cars, []);
  assert.deepEqual(await read("practice/" + capture.activity_id), []);
  const token = waiting.choices[0].token;
  await candidate.dispatchEvent("pointerdown", { button: 0 });
  await home.locator(".runSummary tbody tr").first().waitFor();
  assert.equal((await read("live")).selection, "accepted");
  const duplicate = await page.request.post(
    origin + "/api/live/choose/" + token,
    { headers: { "X-Live-Capture": waiting.capture_id } },
  );
  assert.equal(duplicate.status(), 409);
  console.log("Track fallback and explicit car admission passed.");
  await page.route("**/api/live", async (route) => {
    const response = await route.fetch();
    await route.fulfill({
      response,
      json: {
        ...(await response.json()),
        phase: "obscured",
        choices: [],
        cars: [],
      },
    });
  });
  await home.getByText(/Clear the camera view/).waitFor();
  assert.equal(await home.getByText("Off track", { exact: true }).count(), 0);
  await button("Lap Analysis").waitFor();
  await page.unroute("**/api/live");
  await page.reload();
  await button("End run").waitFor();
  await button("简体中文", page).click();
  await button("结束出车").click();
  await button("返回出车记录").click();
  await home.getByText("练习记录", { exact: true }).click();
  await home
    .locator(".actAssets summary")
    .filter({ hasText: "驾驶段" })
    .first()
    .click();
  const assigned = page.waitForResponse(
    (r) => r.url().includes("/api/practice/") && r.request().method() === "PUT",
  );
  await select("归属车辆").first().selectOption("0");
  const updatedStints = await (await assigned).json();
  assert.ok(updatedStints[0].vehicle > 1);
  const [assignedStint] = updatedStints;
  assert.ok(assignedStint.entry_id && assignedStint.vehicle_id);
  assert.ok(assignedStint.tracks[0].id);
  assert.equal(assignedStint.corrections[0].previous, 1);
  const reopened = await read("practice/" + capture.activity_id);
  assert.deepEqual(reopened[0], assignedStint);
  await button("English", page).click();
  await run("Run 2").waitFor();
  assert.equal((await read("live")).state, "off");
  console.log(
    "Automatic entry, reload, data only Run and vehicle assignment passed.",
  );
  await button("Run data", run("Run 2")).click();
  await home.locator(".runSummary tbody tr").first().waitFor();
  await button("Back to runs").click();
  await button("Live run").click();
  await camera.selectOption({ label: "2 · Track camera" });
  await field("Run name").fill("Afternoon");
  assert.equal(await button("I understand, continue").count(), 0);
  await button("Open camera").click();
  await expectMovingPreview();
  await markOval();
  await home.locator(".runSummary tbody tr").first().waitFor();
  const all = await read("live");
  assert.equal(all.scope, "all");
  assert.equal(all.run_name, "Afternoon");
  assert.ok(!all.selected_only);
  await button("Lap Analysis").click();
  const laps = home.locator(".runLaps section button");
  await laps.first().click({ timeout: 35000 });
  await home.locator(".runPath path").first().waitFor();
  await laps.nth(1).click({ timeout: 40000 });
  await home.locator(".runPath path").nth(1).waitFor();
  assert.equal((await read("live")).run_id, all.run_id);
  await button("End run").click();
  await button("Back to runs").waitFor();
  assert.equal(await home.locator(".runLegend b").count(), 2);
  await button("Back to runs").click();
  await button("Run data", run("Afternoon")).click();
  await button("Lap Analysis").click();
  await laps.nth(1).waitFor();
  const timedRun = await read(
    "practice/" + capture.activity_id + "/runs/" + all.run_id,
  );
  assert.equal(timedRun.reason, "stopped");
  assert.ok(timedRun.laps.length >= 2);
  assert.equal(timedRun.entries[0].review, false);
  assert.equal((await read("live")).state, "off");
  console.log("Live admission, comparison during timing and reopening passed.");
  assert.deepEqual(legacy, []);
  assert.deepEqual(
    errors.filter(
      (msg) => !msg.includes("Failed to load resource") || !msg.includes("409"),
    ),
    [],
  );
  console.log(
    "Activity checks passed for Run imports, separate measurements and a pinned map.",
  );
} finally {
  await browser.close();
}
