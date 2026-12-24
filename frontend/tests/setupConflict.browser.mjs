import assert from "node:assert/strict";
import { editorHeaders } from "./manualLimits.browser.mjs";

const version = "x-rc-setup";
const button = (scope, name) => scope.getByRole("button", { name, exact: true });

async function editLine(page) {
  const metadata = page.waitForResponse("**/api/videos/*");
  await page.locator(".actRun .actOpen").first().click();
  await button(page.locator("[data-analysis-desk]"), "All tools").click();
  await page.locator(".track-menu .pop-btn").click();
  await page.getByRole("button", { name: /Move the finish line/ }).click();
  await button(page.getByRole("dialog"), "Clear line").click();
  return metadata;
}

async function save(page, label) {
  const response = page.waitForResponse("**/api/videos/*/calibration/finish");
  await button(page, label).click();
  return response;
}

async function checkPendingOutline(page, url, original) {
  // A newly mapped source can have a saved outline before the browser sees
  // the response. Opening Track must wait for that version to arrive.
  await page.route(url, async (route) => {
    const response = await route.fetch();
    const video = await response.json();
    video.tracked = false;
    video.calibration.limits_checked = false;
    video.calibration.drive_mask = null;
    await route.fulfill({ response, json: video });
  }, { times: 1 });
  const release = Promise.withResolvers();
  await page.route(url + "/calibration/backfill-limits", async (route) => {
    const headers = editorHeaders(route);
    const response = await page.request.put(url + "/calibration", { headers, data: original });
    try {
      assert.ok(response.ok());
      await button(page, "Track").click();
      await page.locator(".track-above").waitFor();
      release.resolve(response.headers()[version]);
    } catch (error) {
      release.reject(error);
    } finally {
      await route.fulfill({ response });
    }
  }, { times: 1 });
  await page.reload();
  const preview = page.waitForResponse(url + "/overhead");
  await page.locator(".actRun .actOpen").first().click();
  const [response, committed] = await Promise.all([preview, release.promise]);
  assert.equal(response.request().headers()[version], committed);
  assert.ok(response.ok());
  await page.locator(".track-above img").waitFor();
}

export async function checkSetupConflict(page, origin) {
  await page.goto(origin);
  const loaded = await editLine(page);
  const original = (await loaded.json()).calibration;
  const peer = await page.context().browser().newPage();
  peer.setDefaultTimeout(8500);
  try {
    await peer.goto(origin);
    const other = await editLine(peer);
    assert.equal(other.url(), loaded.url());
    assert.equal(other.headers()[version], loaded.headers()[version]);
    // Change only the line, keeping the same overhead projection in both windows.
    const plane = peer.locator(".of-plane");
    await plane.locator("img").evaluate((img) => img.decode());
    const { width, height } = await plane.boundingBox();
    for (const y of [0.15, 0.4])
      await plane.click({ position: { x: width * 0.42, y: height * y } });
    const moved = await save(peer, "Save finish line");
    assert.ok(moved.ok());
    const newer = await moved.json();
    assert.notDeepEqual(newer.finish, original.finish);

    const stale = await save(page, "Remove finish line");
    assert.equal(stale.status(), 409, "The older window erased the new finish line");
    assert.equal(stale.headers()["x-rc-conflict"], "setup");
    assert.ok(loaded.headers()[version]);
    assert.equal(stale.request().headers()[version], loaded.headers()[version]);
    assert.equal(moved.request().headers()[version], loaded.headers()[version]);
    const latest = moved.headers()[version];
    assert.ok(latest && latest !== loaded.headers()[version]);
    await page.getByRole("dialog").getByText(
      "Calibration changed. Reopen this Run before editing.", { exact: true },
    ).waitFor();

    const retry = await save(page, "Remove finish line");
    assert.equal(retry.status(), 409);
    assert.equal(retry.request().headers()[version], loaded.headers()[version]);
    await button(page, "Close finish line").click();

    // A preview must not combine the newer projection and the old draft.
    const check = page.waitForResponse(loaded.url() + "/limits?detect=true");
    await page.locator("button.track-limits-toggle").click();
    const preview = await check;
    assert.equal(preview.status(), 409);
    assert.equal(preview.headers()["x-rc-conflict"], "setup");
    assert.equal(preview.request().headers()[version], loaded.headers()[version]);
    const alert = page.locator(".report-refresh");
    await alert.getByText("Calibration changed. Reopen this Run before editing.").waitFor();
    assert.equal(await page.getByRole("dialog").count(), 0);
    await button(alert, "Back to runs").and(page.locator(":focus")).waitFor();
    await page.keyboard.press("Enter");
    const reopened = await editLine(page);
    assert.deepEqual((await reopened.json()).calibration, newer);
    assert.equal(reopened.headers()[version], latest);
    const refreshed = page.waitForResponse(loaded.url() + "/results");
    const cleared = await save(page, "Remove finish line");
    assert.ok(cleared.ok());
    assert.equal(cleared.request().headers()[version], latest);
    assert.deepEqual((await (await refreshed).json()).calibration.finish, []);
    console.log("An older window cannot erase a new finish line or open a mismatched preview. Reopening permits the edit.");
  } finally {
    await peer.close();
    const current = await page.request.get(loaded.url());
    const token = current.headers()[version];
    const restored = await page.request.put(loaded.url() + "/calibration", {
      headers: token ? { [version]: token } : {},
      data: original,
    });
    assert.ok(restored.ok());
    assert.deepEqual(await restored.json(), original);
  }
  await checkPendingOutline(page, loaded.url(), original);
}
