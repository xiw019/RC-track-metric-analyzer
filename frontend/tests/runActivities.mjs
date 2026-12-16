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
  const dialog = page.locator("dialog.activities");
  const button = (name, scope = dialog) =>
    scope.getByRole("button", { name, exact: true });
  const field = (name) => dialog.getByLabel(name, { exact: true });
  const select = (name) => dialog.getByRole("combobox", { name, exact: true });
  const run = (name) => dialog.locator(".actRun").filter({ hasText: name });
  const heading = (name) => dialog.getByRole("heading", { name, exact: true });
  async function read(path) {
    const response = await page.request.get(origin + "/api/" + path);
    assert.equal(response.status(), 200);
    return response.json();
  }
  async function openActivities() {
    await frame.locator("#lap00").waitFor();
    await frame.locator('#ctx select[aria-label="Session"]').selectOption("-1");
    await button("New session").waitFor();
  }
  async function createSession(name) {
    await button("New session").click();
    await field("Activity name").fill(name);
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

  await page.goto(origin);
  await openActivities();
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
  await dialog.getByRole("img", { name: "Track limits" }).waitFor();

  await button("Sessions").click();
  await button("Edit session").click();
  await field("Activity name").fill("Thursday Practice");
  await select("Track map").selectOption({ label: "A Track / Oval / v1" });
  await select("Event").selectOption("new");
  await field("Event name").fill("Club night");
  await button("Create event").click();
  await button("Save changes").click();
  await heading("Thursday Practice").waitFor();
  await dialog.getByText("Club night", { exact: true }).waitFor();
  await button("Rename event").click();
  await field("Event name").fill("Thursday Club");
  await button("Save changes").click();
  await dialog.getByText("Thursday Club", { exact: true }).waitFor();

  await linkRecording("Warmup");
  await linkRecording("Test tires", true);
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
  await dialog.getByText("v2", { exact: true }).waitFor();
  const [venue] = await read("track-library");
  const versions = venue.layouts[0].revisions;
  assert.equal(versions[1].video_id, full.id);
  assert.equal(activity.track_revision_id, versions[0].id);
  await button("Sessions").click();

  const [result] = await Promise.all([
    page.waitForResponse(
      (r) => r.url() === origin + "/api/videos/" + full.id + "/results",
    ),
    button("Open run", run("Warmup")).click(),
  ]);
  assert.equal((await result.json()).cars[0].laps.length, 2);
  await dialog.waitFor({ state: "hidden" });
  assert.equal(
    await frame.locator("#ctx > select option:checked").innerText(),
    "Thursday Practice / Warmup / Oval.avi",
  );
  await openActivities();
  await button("Open run", run("Test tires")).click();
  await button("Back to runs", page).click();
  await heading("Thursday Practice").waitFor();

  await createSession("Race");
  assert.equal(await dialog.locator(".actRun").count(), 0);
  await button("New run").click();
  await button("Create run").click();
  await run("Run 1").waitFor();
  await page.reload();
  await openActivities();
  await dialog
    .locator(".actPick")
    .filter({ hasText: "Thursday Practice" })
    .click();
  await heading("Thursday Practice").waitFor();
  await dialog.getByText("A Track / Oval / v1", { exact: true }).waitFor();
  assert.equal(await dialog.locator(".actRun").count(), 2);
  await button("简体中文").click();
  await button("新建出车").waitFor();
  await dialog.locator(".actPick").filter({ hasText: "Race" }).click();
  await heading("Race").waitFor();
  await run("Run 1").waitFor();
  await button("新建出车").click();
  await field("出车名称").fill("   ");
  await button("创建出车").click();
  await run("Run 2").waitFor();
  assert.equal(await dialog.locator(".actRun").count(), 2);
  await button("English").click();
  await button("New session").waitFor();

  // The original import path should still work after leaving a linked Run.
  await dialog
    .locator(".actPick")
    .filter({ hasText: "Thursday Practice" })
    .click();
  await button("Open run", run("Test tires")).click();
  await dialog.waitFor({ state: "hidden" });
  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    button("Import video", page.locator(".mast")).click(),
  ]);
  await chooser.setFiles(
    join(process.env.RC_STUDIO_DATA, "users", "local", "videos", "Oval.avi"),
  );
  await button("Sessions", page.locator(".mast")).waitFor();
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
