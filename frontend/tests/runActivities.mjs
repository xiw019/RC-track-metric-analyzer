import assert from "node:assert/strict";
import { checkPreviewReconnect } from "./previewReconnect.browser.mjs";
import { stopDuringReview } from "./liveReview.browser.mjs";
import { checkTimingBoard } from "./timingBoard.browser.mjs";
import { checkTimingFailure } from "./timingFailure.browser.mjs";
import { checkEditorNavigation } from "./editorNavigation.browser.mjs";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { chromium } from "playwright-core";
import { checkPhotoLimit, checkVehicleLibrary } from "./vehicleLibrary.browser.mjs";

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
    expectedFailures.push({ url: route.request().url(), status: 503 });
    await route.fulfill({ status: 503, json: { detail: "Busy" } });
  }
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() !== "error") return;
    const index = expectedFailures.findIndex(({ url, status }) =>
      url === message.location().url &&
      message.text().includes("Failed to load resource") &&
      message.text().includes("status of " + status),
    );
    if (index >= 0) {
      expectedFailures.splice(index, 1);
      return;
    }
    errors.push(message.text() + " " + message.location().url);
  });
  const frame = page.locator("[data-analysis-desk]");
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
  const detections = [];
  page.on("request", (req) => {
    if (new URL(req.url()).pathname.includes("/sessions"))
      legacy.push(req.url());
    if (req.url() === origin + "/api/videos") opened.push(req.url());
    if (new URL(req.url()).pathname === "/api/live/track") detections.push(req.url());
    // Reopening a mapped recording must neither rescan nor rewrite its calibration.
    if (
      req.url().includes("/calibration") &&
      (req.method() === "PUT" || req.url().includes("/calibration/auto"))
    )
      calibrationWrites.push(req.url());
    if (req.url().startsWith(origin + "/api/videos/")) opened.push(req.url());
  });
  async function calibrateOval(id) {
    const url = origin + "/api/videos/" + id;
    const metadata = await page.request.get(url);
    assert.ok(metadata.ok());
    assert.equal((await metadata.json()).calibration, null);
    const saved = await page.request.put(url + "/calibration", {
      headers: { "X-RC-Setup": metadata.headers()["x-rc-setup"] },
      data: {
        points: [[10, 10], [310, 10], [310, 170], [10, 170]],
        width: 6,
        height: 3.2,
        finish: [[160, 10], [160, 60]],
        // A clipped corner distinguishes the two ends of the oval.
        drive_mask: {
          outer: [[7, 13.4], [13, 13.4], [13, 16.6], [7.4, 16.6], [7, 16.3]],
          holes: [],
        },
      },
    });
    assert.ok(saved.ok(), await saved.text());
  }
  async function measure(id) {
    const url = origin + "/api/videos/" + id;
    const metadata = await page.request.get(url);
    assert.ok(metadata.ok());
    const response = await page.request.post(
      url + "/track",
      {
        headers: { "X-RC-Tracks": "none", "X-RC-Setup": metadata.headers()["x-rc-setup"] },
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
    assert.equal(await page.locator("[data-analysis-desk]").count(), 0);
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
  await page.goto(origin);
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
  await calibrateOval(warmup.id);
  await measure(warmup.id);
  await page.reload();
  await button("Open run", run("Warmup")).waitFor();
  await run("Warmup").getByText("Report ready", { exact: true }).waitFor();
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
  await assets.getByText("Linked range", { exact: true }).waitFor();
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
  await calibrateOval(clip.id);
  await page.route("**/api/track-library/matches/**", failProbe, { times: 1 });
  await button("Identify track").click();
  await home.getByText("Busy", { exact: true }).waitFor();
  await button("Retry").click();
  await home.getByText("Busy", { exact: true }).waitFor({ state: "hidden" });
  await page.route("**/api/track-library/registrations/**", async (route) => {
    const response = await route.fetch();
    const view = await response.json();
    view.bird.image = "data:image/png;base64,YQ==";
    await route.fulfill({ response, json: view });
  }, { times: 1 });
  await page.route("**/api/track-library/registrations/**", failProbe, { times: 1 });
  await button("Align camera").click();
  await home.getByText("Busy", { exact: true }).waitFor();
  await button("Retry").click();
  await home.getByText("Could not load the camera image.", { exact: true }).waitFor();
  await button("Retry").press("Enter");
  await home.getByLabel("Calibrated camera", { exact: true }).waitFor();
  const cameraSource = select("Camera source");
  assert.ok(await cameraSource.evaluate((el) => el.closest("section") === document.activeElement));
  await select("Recording to identify").selectOption(clip.id);
  await home.locator(".trackMatch polygon").first().waitFor();
  assert.equal(await cameraSource.inputValue(), full.id);
  await button("Confirm match").click();
  await home.getByText("Camera match confirmed", { exact: true }).waitFor();
  await cameraSource.selectOption(clip.id);
  await home.locator(".alignmentOverlay path").waitFor();
  await button("Close matching").click();
  assert.equal(await cameraSource.inputValue(), clip.id);
  await button("Close alignment").click();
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
  // Drag the corner at 6 m, 4 m. Escape gives up the drag and keeps the map open.
  const outline = home.getByLabel("Edit outline");
  await outline.scrollIntoViewIfNeeded();
  const onScreen = (x, y) => outline.evaluate((node, [x, y]) => {
    const p = new DOMPoint(x, y).matrixTransform(node.getScreenCTM());
    return [p.x, p.y];
  }, [x, y]);
  const corner = async () => [Number(await field("X (m)").inputValue()), Number(await field("Y (m)").inputValue())];
  for (const cancel of [true, false]) {
    await page.mouse.move(...await onScreen(6, 4));
    await page.mouse.down();
    await page.mouse.move(...await onScreen(5, 3), { steps: 4 });
    const [x, y] = await corner();
    assert.ok(Math.abs(x - 5) < 0.05 && Math.abs(y - 3) < 0.05, `Dragged corner at ${x}, ${y}`);
    if (cancel) await page.keyboard.press("Escape");
    await page.mouse.up();
    assert.deepEqual(await corner(), cancel ? [6, 4] : [x, y]);
  }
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
  for (const width of [720, 768, 1366]) {
    await page.setViewportSize({ width, height: 768 });
    assert.equal(await views.count(), 2);
    for (const view of await views.all()) {
      const box = await view.boundingBox();
      assert.ok(
        box && box.width > 160 && box.x >= 0 && box.x + box.width <= width,
        `Alignment viewport at ${width}px: ${JSON.stringify(box)}`,
      );
    }
  }
  await button("关闭配准").click();
  await button("English", page).click();

  const [result] = await Promise.all([
    page.waitForResponse(
      (r) => r.url() === origin + "/api/videos/" + full.id + "/editor",
    ),
    button("Open run", run("Warmup")).click(),
  ]);
  assert.equal((await result.json()).result.cars[0].samples.length, 46);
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
  // This camera file also belongs to Warmup. Its other clip must come back
  // under Test tires before the original editor can give up the selection.
  const clipUrl = origin + "/api/videos/" + clip.id + "/editor";
  const beforeSwitch = opened.length;
  const pending = Promise.withResolvers();
  const releaseSwitch = Promise.withResolvers();
  await page.route(clipUrl, async (route) => {
    const response = await route.fetch();
    const headers = response.headers();
    assert.equal(headers["x-rc-session"], activity.id);
    assert.equal(headers["x-rc-run"], activity.runs[1].id);
    assert.equal(headers["x-rc-source"], clip.id);
    pending.resolve();
    await releaseSwitch.promise;
    await route.fulfill({ response, headers: { ...headers, "x-rc-run": activity.runs[0].id } });
  }, { times: 1 });
  // Two changes in one event turn must share one pending source read.
  const playhead = frame.locator("#slider");
  await playhead.fill("20");
  await switcher.focus();
  await switcher.evaluate((select, id) => {
    for (let i = 0; i < 2; i++) {
      select.value = id;
      select.dispatchEvent(new Event("change", { bubbles: true }));
    }
  }, clip.id);
  await pending.promise;
  try {
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");
    // A queued command from the old desk cannot open editing tools while loading.
    await frame.getByRole("button", { name: "Tracking", exact: true }).evaluate((el) => el.click());
    await page.evaluate(() => new Promise(requestAnimationFrame));
    assert.equal(await page.locator(".stepper").count(), 0);
    assert.equal(await frame.count(), 1);
  } finally {
    releaseSwitch.resolve();
  }
  await page.getByText("Run source unavailable.", { exact: true }).waitFor();
  assert.deepEqual(opened.slice(beforeSwitch).filter((url) => url === clipUrl), [clipUrl]);
  assert.equal(await switcher.inputValue(), full.id);
  assert.equal(await playhead.inputValue(), "20");
  assert.ok(await switcher.evaluate((el) => el.getRootNode().activeElement === el));
  assert.equal(await page.locator(".editorName").innerText(), "Thursday Practice / Warmup");
  await switcher.selectOption(clip.id);
  await frame.waitFor({ state: "detached" });
  assert.equal(await page.locator(".editorName").innerText(), "Thursday Practice / Test tires");
  await button("Back to runs", page).waitFor();
  await button("简体中文", page).click();
  const back = button("返回出车记录", page);
  await back.waitFor();
  for (const width of [1366, 1080, 720]) {
    await page.setViewportSize({ width, height: 768 });
    const box = await back.boundingBox();
    assert.ok(
      box && box.height >= 40 && box.x >= 0 && box.x + box.width <= width,
    );
  }
  await back.click();
  await heading("Thursday Practice").waitFor();
  // The editor switched from Warmup to Test tires before changing language.
  await run("Test tires").locator(".actOpen:focus").waitFor();
  await page.setViewportSize({ width: 1366, height: 768 });
  await button("English", page).click();

  await button("Open run", run("Warmup")).click();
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
  const search = field("Find a session or track");
  await search.fill("old event name");
  await home.getByText("No matching sessions", { exact: true }).waitFor();
  await heading("Race").waitFor();
  await search.fill("  thURSday CLUB  ");
  assert.equal(await home.locator(".actPick").count(), 1);
  await search.fill("");
  await home
    .locator(".actPick")
    .filter({ hasText: "Thursday Practice" })
    .click();
  await heading("Thursday Practice").waitFor();
  await home.getByText("A Track / Oval / v1", { exact: true }).waitFor();
  assert.equal(await home.locator(".actRun").count(), 2);
  await button("简体中文", page).click();
  await button("新建出车").waitFor();
  for (const width of [1080, 1366, 1440, 2560, 720]) {
    await page.setViewportSize({ width, height: 800 });
    assert.ok(
      await page.evaluate(() => document.body.scrollWidth <= innerWidth),
    );
  }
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
  const raceRun = run("Run 1");
  assert.equal(await raceRun.locator(".actOpen").count(), 1);
  assert.ok(await button("Open run", run("Run 2")).isDisabled());
  const sources = raceRun.locator(".actAssets");
  await sources.locator("summary").press("Enter");
  assert.equal(await sources.getAttribute("open"), null);
  const beforeChoice = opened.length;
  await button("Open run", raceRun).press("Enter");
  const setup = button("Set up video", raceRun);
  await setup.first().and(page.locator(":focus")).waitFor();
  await page.keyboard.press("Tab");
  await setup.last().and(page.locator(":focus")).waitFor();
  assert.equal(opened.length, beforeChoice, "Choosing a source cannot open a video implicitly");
  await measure(race.runs[0].sources[0].id);
  await page.reload();
  await search.fill("RaCE");
  await home.locator(".actPick").filter({ hasText: "Race" }).click();
  await button("Open report", run("Run 1")).click();
  await switcher.waitFor();
  assert.deepEqual(await switcher.locator("option").allTextContents(), [
    "Race / Run 1 / 1 · Oval.avi",
    "Race / Run 1 / 2 · Oval.avi",
  ]);
  await button("Back to runs", frame).click();
  await heading("Race").waitFor();
  assert.equal(await search.inputValue(), "RaCE");
  assert.equal(await home.locator(".actPick").count(), 1);
  await search.fill("");

  // A drop inside the source form stays in the selected Run.
  await home
    .locator(".actPick")
    .filter({ hasText: "Thursday Practice" })
    .click();
  async function checkLinkedRange() {
    await button("Cars", page.locator("nav.stepper")).click();
    const controls = page.locator(".analysis-range");
    const start = page.getByLabel("Analysis start time", { exact: true });
    const end = page.getByLabel("Analysis end time", { exact: true });
    const slider = page.getByRole("slider", { name: "Playback position" });
    const reset = button("Full clip", controls);
    const whole = button("Whole clip", page);
    await start.waitFor();
    assert.equal(await start.inputValue(), "00:05.000");
    assert.equal(await end.inputValue(), "00:10.000");
    await slider.fill("99");
    assert.ok(await button("Set start", controls).isDisabled());
    assert.ok(await button("10 s", controls).isDisabled());
    await slider.press("i");
    assert.equal(await slider.inputValue(), "99");
    await slider.fill("201");
    assert.ok(await button("Set end", controls).isDisabled());
    await slider.press("o");
    assert.equal(await slider.inputValue(), "201");
    assert.equal(await whole.getAttribute("aria-pressed"), "true");
    assert.ok(await reset.isDisabled());
    assert.equal(await button("First 30 s", page).count(), 0);

    // Observe every reported frame, even if Chrome paints the first one briefly.
    const loop = button("Loop", page);
    if (await loop.getAttribute("aria-pressed") === "true") await loop.click();
    const playback = await slider.evaluateHandle((input) => {
      const frames = [];
      const observer = new MutationObserver(() => frames.push(input.valueAsNumber));
      observer.observe(input, { attributes: true, attributeFilter: ["aria-valuetext"] });
      return { frames, observer };
    });
    const preview = button("Preview range", controls);
    await preview.click();
    await button("Pause preview", controls).waitFor();
    await preview.waitFor();
    const frames = await playback.evaluate(({ frames, observer }) => {
      observer.disconnect();
      return frames;
    });
    await playback.dispose();
    assert.equal(frames[0], 100);
    assert.equal(frames.at(-1), 200);
    assert.ok(frames.some((n) => n > 100 && n < 200));
    assert.ok(frames.every((n) => n >= 100 && n <= 200));
    assert.equal(await slider.inputValue(), "200");
    await start.fill("F99");
    assert.equal(await start.getAttribute("aria-invalid"), "true");
    await start.press("Escape");
    await end.fill("F201");
    assert.equal(await end.getAttribute("aria-invalid"), "true");
    await end.press("Escape");
    await slider.fill("125");
    await slider.press("i");
    assert.equal(await start.inputValue(), "00:06.250");
    await slider.fill("180");
    await slider.press("o");
    assert.equal(await end.inputValue(), "00:09.000");
    assert.equal(await button("Choose part", page).getAttribute("aria-pressed"), "true");
    await reset.click();
    assert.equal(await slider.inputValue(), "100");
    assert.equal(await end.inputValue(), "00:10.000");
    await slider.fill("195");
    await button("10 s", controls).click();
    assert.equal(await start.inputValue(), "00:09.750");
    assert.equal(await end.inputValue(), "00:10.000");
    await whole.click();
    assert.equal(await start.inputValue(), "00:05.000");
    assert.equal(await slider.inputValue(), "100");
    assert.equal(await whole.getAttribute("aria-pressed"), "true");
    await button("简体中文", page).click();
    await button("完整片段", page).waitFor();
    assert.ok(await button("重置为完整片段", controls).isDisabled());
    await button("选择片段", page).click();
    await page.getByText(/移动播放头.*设为起点.*设为终点/).waitFor();
    await button("English", page).click();
    await whole.waitFor();
    console.log("Linked Run range controls respected F100 through F200 in both languages.");
  }
  await button("Open run", run("Test tires")).click();
  await home.waitFor({ state: "hidden" });
  await checkLinkedRange();
  await checkEditorNavigation({ page, frame, button, run, switcher });
  await button("Back to runs", page).click();
  await heading("Thursday Practice").waitFor();
  assert.deepEqual(calibrationWrites, []);
  const path = join(
    process.env.RC_STUDIO_DATA,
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
  // A failed library read must not discard the upload or attach it before confirmation.
  await page.route(origin + "/api/videos", failProbe, { times: 1 });
  await button("Link video", run("Test tires")).click();
  const link = home.locator(".actDrop");
  const retryLibrary = button("Retry", link);
  await retryLibrary.waitFor();
  await drop(link);
  await button("Add source").and(page.locator(":enabled")).waitFor();
  const uploaded = await select("Recording").inputValue();
  assert.ok(uploaded);
  await retryLibrary.click();
  await select("Recording").locator("option").nth(2).waitFor({ state: "attached" });
  assert.equal(await select("Recording").inputValue(), uploaded);
  assert.equal(await select("Recording").locator(`option[value="${uploaded}"]`).count(), 1);
  assert.deepEqual((await read("activities")).find((s) => s.id === activity.id).runs[1].sources, [clip]);
  await button("Add source").click();
  await run("Test tires").locator(".actSource").nth(1).waitFor();
  const saved = await read("activities");
  assert.equal(saved.length, 2);
  const changed = saved.find((s) => s.id === activity.id);
  assert.deepEqual(changed.runs[0], activity.runs[0]);
  assert.deepEqual(changed.runs[1].sources[0], clip);
  assert.notEqual(changed.runs[1].sources[1].asset_id, clip.asset_id);
  assert.equal(changed.runs[1].sources[1].tracked, false);

  async function checkSelectionLimit() {
    await button("Skip, laps only", tools).click();
    const manual = button("Add manually", page);
    const camera = page.locator(".rp-overlay");
    await manual.click();
    await page.waitForFunction(() => {
      const still = document.querySelector(".rp-scene img");
      if (still) return still.complete && still.naturalWidth > 0;
      const video = document.querySelector(".rp-scene video");
      return video && video.readyState >= 2 && !video.seeking;
    });
    const view = await camera.boundingBox();
    for (let i = 0; i < 6; i++) {
      if (i) await manual.click();
      await camera.click({
        position: {
          x: view.width * (0.2 + (i % 3) * 0.3),
          y: view.height * (i < 3 ? 0.3 : 0.7),
        },
      });
      await button(i ? `Follow ${i + 1} cars` : "Follow 1 car", page).waitFor();
    }
    await button("Next frame", page).click();
    assert.match(await page.getByRole("slider", { name: "Playback position" })
      .getAttribute("aria-valuetext"), /^Frame 1,/);
    assert.ok(await manual.isDisabled());
    await page.getByText("All six cars are selected. Remove one to add another.", {
      exact: true,
    }).waitFor();
  }

  // Every newly imported oval lacks a grid. Exercise the real fallback
  // before leaving the editor instead of racing its automatic scan.
  async function importOval(action) {
    const gridURL = "**/api/videos/*/calibration/auto?reference=0";
    await page.route(gridURL, (route) => {
      expectedFailures.push({ url: route.request().url(), status: 422 });
      return route.continue();
    }, { times: 1 });
    const scan = page.waitForResponse(gridURL);
    await action();
    const response = await scan;
    assert.equal(response.status(), 422);
    assert.match((await response.json()).detail, /^No reliable grid found\./);
    await trackMissing.waitFor();
    return response.url();
  }
  const trackMissing = page.getByRole("alert").filter({ hasText: "Track not recognized" });
  const firstScan = await importOval(() => drop(home.locator(".sessionRail")));
  assert.equal(
    await page.locator(".editorName").innerText(),
    "Session 3 / Run 1",
  );
  const tools = page.locator("fieldset.tools");
  await button("Finish line", tools).click();
  await page.getByRole("heading", { name: "Mark the finish line" }).waitFor();
  await button("Scale", tools).click();
  await trackMissing.waitFor();
  // The manual tools are already open here. Laps stay available without a track.
  assert.equal(await button("Set up track manually", trackMissing).count(), 0);
  await checkSelectionLimit();
  await button("Set up track manually", trackMissing).waitFor();
  await button("Try again", trackMissing).waitFor();
  await button("简体中文", page).click();
  await page.getByRole("alert").filter({ hasText: "未识别到赛道" })
    .getByText("圈速和圈数仍可正常使用。俯视赛道图、速度、距离、加速度和 G 值需要先设置赛道。", { exact: true }).waitFor();
  await button("English", page).click();
  const settings = page.getByRole("dialog", { name: "Settings", exact: true });
  const learn = settings.getByRole("switch", { name: "Tell similar cars apart" });
  await button("Settings", page).click();
  const initialLearning = await learn.isChecked();
  await learn.click();
  assert.equal(await learn.isChecked(), !initialLearning);
  await button("Done", settings).click();
  await button("Back to runs", page).click();
  await heading("Session 3").waitFor();
  // An unmapped recording is scanned once. Reopening it waits for the driver.
  const scans = calibrationWrites.length;
  await button("Open run", run("Run 1")).click();
  await trackMissing.waitFor();
  const steps = page.getByRole("navigation", { name: "Steps" });
  await steps.getByRole("button", { name: "Track" }).click();
  await button("Clear corners", tools).waitFor();
  await steps.getByRole("button", { name: "Cars" }).click();
  await button("Dismiss", trackMissing).click();
  assert.equal(await trackMissing.count(), 0);
  assert.equal(calibrationWrites.length, scans);
  await button("Back to runs", page).click();
  await heading("Session 3").waitFor();
  await button("Settings", page).click();
  assert.equal(await learn.isChecked(), !initialLearning);
  const beforeModalDrop = opened.length;
  await drop(settings);
  await learn.click();
  await button("Done", settings).click();
  assert.equal(opened.length, beforeModalDrop);
  const [created, ...prior] = await read("activities");
  assert.deepEqual(prior, saved);
  assert.equal(created.runs.length, 1);
  assert.equal(created.runs[0].sources.length, 1);
  const [source] = created.runs[0].sources;
  assert.notEqual(source.id, source.asset_id);
  assert.equal(firstScan, origin + "/api/videos/" + source.id + "/calibration/auto?reference=0");
  assert.ok(opened.includes(origin + "/api/videos/" + source.id + "/editor"));
  assert.ok(!opened.some((url) => url.startsWith(origin + "/api/videos/" + source.asset_id)));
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
  // A background drop must never replace a draft or create a different Session.
  await button("New run").click();
  await field("Run name").fill("Unsaved run");
  const requestsBeforeDrop = opened.length;
  await drop(home.locator(".sessionRail"));
  await drop(home.locator(".actMain"));
  assert.equal(await field("Run name").inputValue(), "Unsaved run");
  assert.ok(await button("Cancel").isEnabled());
  await field("Run name").press("Escape");
  await button("New run").waitFor();
  assert.equal(opened.length, requestsBeforeDrop);
  assert.deepEqual(writes, []);
  let previous = created;
  for (const n of [2, 3, 4]) {
    const scanURL = await importOval(async () => {
      if (n === 2) return drop(home.locator(".actMain"));
      if (n === 4) await button("New run").click();
      const [picker] = await Promise.all([
        page.waitForEvent("filechooser"),
        button("Add run from video").click(),
      ]);
      await picker.setFiles(path);
    });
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
    assert.equal(scanURL, origin + "/api/videos/" + linked.id + "/calibration/auto?reference=0");
    assert.ok(opened.includes(origin + "/api/videos/" + linked.id + "/editor"));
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
  assert.equal(await home.locator(".actRun").count(), previous.runs.length);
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
  assert.equal(await home.locator(".actRun").count(), beforeTrash.runs.length - 1);
  assert.equal(await run("Run 2").count(), 0);
  await button("Undo").click();
  await run("Run 2").waitFor();
  assert.deepEqual((await read(activityPath)).runs, beforeTrash.runs);

  await button("简体中文", page).click();
  await page.setViewportSize({ width: 720, height: 800 });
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
  assert.equal(await home.locator(".actRun").count(), beforeTrash.runs.length - 1);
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
  await button("Open run", run("Warmup")).waitFor();
  await run("Warmup").getByText("Report ready", { exact: true }).waitFor();
  assert.deepEqual(
    (await read("activities"))[0].runs,
    prior.find((s) => s.name === "Thursday Practice").runs,
  );
  await createSession("Camera practice");
  let statusAttempts = 0;
  let deviceAttempts = 0;
  // Hold each successful retry until Chrome has observed its error message.
  // Otherwise a slow browser can miss the entire 500 ms retry interval.
  const statusReady = Promise.withResolvers();
  const devicesReady = Promise.withResolvers();
  await page.route("**/api/live", async (route) => {
    if (++statusAttempts === 1) return failProbe(route);
    await statusReady.promise;
    await route.continue();
  });
  await page.route("**/api/live/devices", async (route) => {
    if (++deviceAttempts === 1) return failProbe(route);
    await devicesReady.promise;
    await route.continue();
  });
  await button("Live camera").click();
  await retrying.waitFor();
  statusReady.resolve();
  await home
    .getByText("Could not list cameras. Retrying…", { exact: true })
    .waitFor();
  devicesReady.resolve();
  const camera = select("Windows camera");
  await camera.locator("option").nth(2).waitFor({ state: "attached" });
  assert.equal(statusAttempts, 2);
  assert.equal(deviceAttempts, 2);
  await page.unroute("**/api/live");
  await page.unroute("**/api/live/devices");
  console.log("Desktop camera action and automatic recovery passed.");
  assert.equal((await read("live")).state, "off");
  const picture = home.locator(".livePicture canvas");
  async function expectMovingPreview() {
    await home.getByText("Live preview", { exact: true }).waitFor();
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
  assert.equal(await select("Timing mode").inputValue(), "automatic");
  assert.ok(await button("Open camera").isDisabled());
  await select("Timing mode").selectOption("");
  await camera.selectOption({ label: "2 · Track camera" });
  await button("Refresh").click();
  await button("Open camera").click();
  await expectMovingPreview();
  await page.reload();
  await expectMovingPreview();
  // A manual capture only previews and records. It never offers track marks.
  assert.equal(
    await home.locator(".liveTools, .liveGuide, .livePicture svg").count(),
    0,
  );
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
  await checkPreviewReconnect({ page, home, button, read, expectMovingPreview, failProbe });
  const capture = await read("live");
  assert.equal(capture.device, "Track camera");
  assert.equal(capture.port, 0);
  const overlay = home.locator(".livePicture svg");
  await page.reload();
  await home.locator(".livePicture canvas").waitFor();
  await button("简体中文", page).click();
  // The save commits, but its response is lost. Reconcile with a read and
  // return to the refreshed Session without issuing a second stop.
  let manualStops = 0;
  await page.route("**/api/live/stop", async (route) => {
    manualStops++;
    assert.equal(route.request().headers()["x-rc-capture"], capture.capture_id);
    const response = await route.fetch();
    assert.equal(response.status(), 200);
    await page.waitForTimeout(500);
    await failProbe(route);
  });
  await button("停止并保存出车").click();
  await home.getByText("相机已关闭，请核对出车数据以确认保存结果。", { exact: true }).waitFor();
  await button("返回出车记录").click();
  await run("Run 1").waitFor();
  assert.equal(manualStops, 1);
  assert.equal((await read("activities/" + capture.activity_id)).runs.length, 1);
  await page.unroute("**/api/live/stop");
  assert.equal((await read("live")).state, "off");
  await button("实时相机").click();
  await select("Windows 摄像头").waitFor();
  await button("关闭").click();
  await button("English", page).click();
  await button("Open run", run("Run 1")).waitFor();
  await button("Live camera").click();
  await camera.locator("option").nth(2).waitFor({ state: "attached" });
  await camera.selectOption({ label: "2 · Track camera" });
  assert.equal(await select("Timing mode").inputValue(), "automatic");
  assert.equal(await select("Keep video").inputValue(), "data");
  assert.equal(await select("Vehicles to time").inputValue(), "all");
  await select("Vehicles to time").selectOption("selected");
  assert.ok(await button("Open camera").isDisabled());
  await field("Do not show again").check();
  await button("I understand, continue").click();
  assert.deepEqual(detections, []);
  // Automatic timing scans the first usable picture without a click. The oval has no tiles.
  const automatic = page.waitForRequest((req) => req.method() === "POST" && req.url() === origin + "/api/live/track");
  await button("Open camera").click();
  await automatic;
  await trackMissing.waitFor();
  await expectMovingPreview();
  assert.equal(detections.length, 1);
  assert.equal(await button("Start recording").count(), 0);
  await overlay.waitFor();
  // The oval has no tiles. Exercise the map and loss states separately from
  // the real failed scan and manual fallback below. A reviewed map asks for no match.
  let track = {
    state: "ready",
    id: "fixture",
    width: 640,
    height: 360,
    ppm: 60,
    finish: [],
    positions: {},
    reviewed: true,
  };
  await page.route("**/api/live/track/fixture", async (route) => {
    const response = await page.request.get(origin + "/api/live/frame");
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
  await home.getByText("Track recognized.", { exact: true }).waitFor();
  assert.equal(await page.getByRole("alert").count(), 0);
  await button("Detect again").waitFor();
  await expectMovingPreview();
  track = { state: "lost" };
  await home.getByText(/Track lost or changed/).waitFor();
  assert.equal(await home.locator(".liveMetric").count(), 0);
  await button("Try again", trackMissing).waitFor();
  await page.unroute("**/api/live");
  await page.unroute("**/api/live/track/fixture");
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
  await button("Try again", trackMissing).click();
  await detection;
  await page.unroute("**/api/live");
  await trackMissing.waitFor();
  await button("Try again", trackMissing).waitFor();
  // Only the driver repeats a scan. Polling and reloading never do.
  assert.equal(detections.length, 2);
  await page.reload();
  await trackMissing.waitFor();
  assert.equal(detections.length, 2);
  await button("Set up track manually", trackMissing).click();
  await home.getByText("Click around the outside of the track, then choose Save area.", { exact: true }).waitFor();
  await button("Track area").click();
  await expectMovingPreview();
  async function markOval(line = true) {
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
    // A line is optional. Drawing one still starts timing.
    await button("Find cars").waitFor();
    if (!line) return button("Find cars").click();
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
  assert.equal(waiting.selected_only, true);
  assert.deepEqual(waiting.cars, []);
  const practice = "practice/" + capture.activity_id;
  const readStints = async () => (await read("activities/" + capture.activity_id + "/vehicles")).entries;
  assert.deepEqual(await readStints(), []);
  const token = waiting.choices[0].token;
  await candidate.dispatchEvent("pointerdown", { button: 0 });
  await home.locator(".runSummary tbody tr").first().waitFor();
  const duplicate = await page.request.post(
    origin + "/api/live/choose/" + token,
    { headers: { "X-RC-Capture": waiting.capture_id } },
  );
  assert.equal(duplicate.status(), 409);
  console.log("Track fallback and explicit car admission passed.");
  await page.reload();
  await button("End run").waitFor();
  await button("简体中文", page).click();
  await button("结束出车").click();
  await button("返回出车记录").click();
  const historyToggle = home.getByText("练习记录", { exact: true });
  await historyToggle.waitFor();
  assert.equal(await home.locator(".vlTile, .vlHistory option").count(), 0);
  await historyToggle.click();
  await home
    .locator(".actAssets summary")
    .filter({ hasText: "驾驶段" })
    .first()
    .click();
  const [beforeAssignment] = await readStints();
  assert.equal(beforeAssignment.vehicle, 1);
  const assigned = page.waitForResponse(
    (r) => r.url().endsWith("/vehicles?source=live") && r.request().method() === "PATCH",
  );
  const stintForm = home.locator(".vlHistory");
  await stintForm.getByLabel("车辆身份", { exact: true }).selectOption("new");
  await button("归车", stintForm).click();
  const { entries: updatedStints } = await (await assigned).json();
  assert.ok(updatedStints[0].vehicle > 1);
  const [assignedStint] = updatedStints;
  assert.ok(assignedStint.entry_id && assignedStint.vehicle_id);
  assert.ok(assignedStint.track_count > 0);
  assert.ok(!("tracks" in assignedStint));
  assert.equal(assignedStint.id, beforeAssignment.id);
  assert.equal(assignedStint.revision, beforeAssignment.revision + 1);
  assert.ok(!("corrections" in assignedStint));
  const reopened = await readStints();
  assert.deepEqual(reopened[0], assignedStint);
  const photoResponse = (id) =>
    page.request.get(origin + "/api/activities/" + capture.activity_id + "/vehicles/photos/" + id);
  assert.equal((await photoResponse(assignedStint.id)).status(), 204);
  await button("English", page).click();
  await run("Run 2").waitFor();
  assert.equal((await read("live")).state, "off");
  console.log(
    "Automatic entry, reload, data only Run and vehicle assignment passed.",
  );
  await button("Open run", run("Run 2")).click();
  await home.locator(".runSummary tbody tr").first().waitFor();
  await button("Back to runs").click();
  await button("Open run", run("Run 2")).and(page.locator(":focus")).waitFor();
  await button("Live run").click();
  await camera.selectOption({ label: "2 · Track camera" });
  await checkPhotoLimit({ page, home, button, select, field, read });
  await field("Run name").fill("Afternoon");
  assert.equal(await button("I understand, continue").count(), 0);
  await button("Open camera").click();
  await expectMovingPreview();
  await markOval(false);
  await home.locator(".runSummary tbody tr").first().waitFor();
  await home.getByText("Finish line chosen automatically.", { exact: true }).waitFor();
  assert.ok(await button("Finish line").isEnabled());
  const all = await read("live");
  assert.equal(all.scope, "all");
  assert.equal(all.run_name, "Afternoon");
  assert.ok(!all.selected_only);
  await checkTimingBoard({ page, home, button, read, failProbe });
  const number = home.locator(".metricLaps td button").first();
  await number.waitFor({ timeout: 35000 });
  const right = (cell) => cell.evaluate((el) => {
    const { right } = el.getBoundingClientRect();
    return el.matches("th") ? right - parseFloat(getComputedStyle(el).paddingRight) : right;
  });
  assert.ok(Math.abs(await right(number) - await right(home.locator(".metricLaps th").nth(2))) < 1.5,
    "A lap number stands under its header");
  await button("Lap Analysis").click();
  const laps = home.locator(".runLaps section button");
  await laps.first().click({ timeout: 35000 });
  await home.locator(".runPath path").first().waitFor();
  await laps.nth(1).click({ timeout: 40000 });
  await home.locator(".runPath path").nth(1).waitFor();
  // A roster refresh must update the legend without clearing the comparison.
  const summary = "**/api/activities/" + all.activity_id + "/runs/" + all.run_id + "/metrics?source=live";
  const legend = home.locator(".runLegend span");
  await page.route(summary, async (route) => {
    const response = await route.fetch();
    const data = await response.json();
    for (const car of data.cars) car.label = "New name";
    await route.fulfill({ response, json: data });
  });
  try {
    await legend.filter({ hasText: /^New name · / }).nth(1).waitFor();
    assert.equal(await laps.nth(1).getAttribute("aria-pressed"), "true");
    assert.equal(await home.locator(".runPath path").count(), 2);
  } finally {
    await page.unroute(summary);
  }
  await legend.filter({ hasText: /^New name · / }).first().waitFor({ state: "detached" });
  assert.equal((await read("live")).run_id, all.run_id);
  await home.getByText(/Photo limit reached/).waitFor();
  assert.equal((await read("live")).photo_limit_reached, true);
  assert.equal((await read("live/photo-archive")).count, 1);
  await button("Timing board").click();
  await home.locator(".timingBoard").waitFor();
  await home.getByText(/Photo limit reached/).waitFor();
  await stopDuringReview({ page, home, button, all });
  assert.equal(await home.locator(".runLegend b").count(), 2);
  await button("Back to runs").click();
  await button("Open run", run("Afternoon")).and(page.locator(":focus")).waitFor();
  await button("Open run", run("Afternoon")).click();
  await button("Lap Analysis").click();
  await laps.nth(1).waitFor();
  const timedRun = await read(
    "activities/" + capture.activity_id + "/runs/" + all.run_id + "/metrics?source=live",
  );
  assert.equal(timedRun.open, false);
  assert.ok(timedRun.laps.length >= 2);
  assert.equal((await read("live")).state, "off");
  console.log("Live admission, comparison during timing and reopening passed.");
  await button("Back to runs").click();
  await checkVehicleLibrary({
    page, home, button, field, read, path: "activities/" + capture.activity_id + "/vehicles", photoResponse, runId: all.run_id,
  });
  await checkTimingFailure({
    page, home, button, field, run, camera, read, all, expectedFailures,
    expectMovingPreview, markOval,
  });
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
