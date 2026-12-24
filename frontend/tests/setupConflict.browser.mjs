import assert from "node:assert/strict";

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
    await button(page, "Back to runs").click();
    const reopened = await editLine(page);
    assert.deepEqual((await reopened.json()).calibration, newer);
    assert.equal(reopened.headers()[version], latest);
    const refreshed = page.waitForResponse(loaded.url() + "/results");
    const cleared = await save(page, "Remove finish line");
    assert.ok(cleared.ok());
    assert.equal(cleared.request().headers()[version], latest);
    assert.deepEqual((await (await refreshed).json()).calibration.finish, []);
    console.log("An older window cannot erase a new finish line. Reopening permits the edit.");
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
}
