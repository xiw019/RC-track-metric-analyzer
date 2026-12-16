import assert from "node:assert/strict";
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
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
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
  const calibrationWrites = [];
  page.on("request", (req) => {
    if (req.method() === "PUT" && req.url().includes("/calibration"))
      calibrationWrites.push(req.url());
    if (req.url().startsWith(origin + "/api/videos/")) opened.push(req.url());
  });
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
    await button(clipped ? "Open run" : "Open report", run(name)).waitFor();
  }

  await page.goto(origin);
  await expectHome();
  assert.deepEqual(opened, []);
  await heading("Start your first session").waitFor();
  await button("Saved reports").click();
  await page.getByText("No reports saved yet.").waitFor();
  await button("Close", page.locator(".shelf")).click();
  await createSession("Practice");
  const [empty] = await read("activities");
  assert.equal(empty.event_id, null);
  assert.deepEqual(empty.runs, []);

  await button("Track library").click();
  await field("Track name").fill("A Track");
  await button("Create track").click();
  await field("Layout name").fill("Oval");
  await button("Add layout").click();
  await select("Reference video").selectOption({ label: "Oval.avi" });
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

  await linkRecording("Warmup");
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
  assert.deepEqual([clip.start_frame, clip.end_frame], [100, 200]);

  await button("Track library").click();
  await select("Reference video").selectOption({ value: full.id });
  await button("Publish revision").click();
  await home.getByText("v2", { exact: true }).waitFor();
  const [venue] = await read("track-library");
  const versions = venue.layouts[0].revisions;
  assert.equal(versions[1].video_id, full.id);
  assert.equal(activity.track_revision_id, versions[0].id);
  await button("Sessions").click();

  const [result] = await Promise.all([
    page.waitForResponse(
      (r) => r.url() === origin + "/api/videos/" + full.id + "/results",
    ),
    button("Open report", run("Warmup")).click(),
  ]);
  assert.equal((await result.json()).cars[0].laps.length, 2);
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
  await button("Save report", frame).click();
  assert.equal(
    await page.locator("#sessionName").inputValue(),
    "Thursday Practice / Warmup",
  );
  await button("Close", page.locator(".shelf")).click();
  await switcher.selectOption("1");
  await button("Back to runs", page).click();
  await heading("Thursday Practice").waitFor();

  await button("Open report", run("Warmup")).click();
  await button("Sessions", frame).click();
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
    await button("Open report", run("Run 1")).waitFor();
  }
  await run("Run 1").locator(".actSource").nth(1).waitFor();
  await button("Open report", run("Run 1")).click();
  await switcher.waitFor();
  assert.deepEqual(await switcher.locator("option").allTextContents(), [
    "Race / Run 1 / 1 · Oval.avi",
    "Race / Run 1 / 2 · Oval.avi",
  ]);
  await button("Sessions", frame).click();
  await heading("Race").waitFor();

  // The original import path should still work after leaving a linked Run.
  await home
    .locator(".actPick")
    .filter({ hasText: "Thursday Practice" })
    .click();
  await button("Open run", run("Test tires")).click();
  await home.waitFor({ state: "hidden" });
  await button("Back to runs", page).click();
  await heading("Thursday Practice").waitFor();
  assert.deepEqual(calibrationWrites, []);
  await button("Recordings").click();
  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    button("Import video").click(),
  ]);
  await chooser.setFiles(
    join(process.env.RC_STUDIO_DATA, "users", "local", "videos", "Oval.avi"),
  );
  await button("Back to sessions", page).waitFor();
  assert.equal((await read("videos")).length, 2);
  const saved = await read("activities");
  assert.equal(saved.length, 2);
  assert.deepEqual(
    saved.find((item) => item.id === activity.id),
    activity,
  );
  assert.deepEqual(await read("sessions"), []);
  assert.deepEqual(errors, []);
  console.log(
    "Activity checks passed for two Sessions, separate Run views and a pinned map.",
  );
} finally {
  await browser.close();
}
