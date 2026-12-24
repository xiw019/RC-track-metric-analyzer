import assert from "node:assert/strict";
import { uncheckedRecording } from "./limits.browser.mjs";
import { editorHeaders } from "./manualLimits.browser.mjs";

const version = "x-rc-tracks";
const conflict = "The saved tracks changed. Reopen this Run before editing.";
const button = (scope, name) => scope.getByRole("button", { name, exact: true });
const selected = (page) => page.getByLabel("Select car for telemetry").locator("option:checked");
const dialog = (page) => page.getByRole("dialog", { name: "Rename car" });
const input = (page) => dialog(page).getByLabel("Car name", { exact: true });

async function open(page, origin) {
  await page.goto(origin);
  const loaded = page.waitForResponse("**/api/videos/*/editor");
  await page.locator(".actRun .actOpen").first().click();
  await button(page.locator("[data-analysis-desk]"), "All tools").click();
  return loaded;
}

async function rename(page, name) {
  await button(page, "Rename car").click();
  await input(page).fill(name);
  const saved = page.waitForResponse("**/api/videos/*/cars/*");
  await button(dialog(page), "Save name").click();
  const response = await saved;
  if (response.ok()) {
    await dialog(page).waitFor({ state: "hidden" });
    assert.equal(await selected(page).innerText(), name);
  }
  return response;
}

export async function checkRefreshConflict(page, origin) {
  // Simulate replacement during measurement and just before the refresh request.
  for (const status of [409, 200, "empty outline"]) {
    const empty = status === "empty outline";
    await page.goto(origin);
    await page.route("**/api/videos/*/editor", uncheckedRecording, { times: 1 });
    await page.route("**/api/videos/*/calibration/backfill-limits", (route) =>
      route.fulfill({
        headers: { ...editorHeaders(route), ...(empty && { "x-rc-setup": "checked-empty" }) },
        json: { ...route.request().postDataJSON(), limits_checked: true,
          drive_mask: empty ? null : { outer: [[0, 0], [6, 0], [6, 3], [0, 3]], holes: [] } },
      }), { times: 1 });
    const reads = [];
    const watch = (request) => {
      if (/\/api\/videos\/[^/]+\/(editor|results)$/.test(request.url())) reads.push(request.url().split("/").at(-1));
    };
    page.on("request", watch);
    await page.route("**/api/videos/*/results", async (route) => {
      if (empty) {
        // The simulated check completed with no mask. The real server has a different setup.
        assert.equal(route.request().headers()["x-rc-setup"], "checked-empty");
        return route.continue();
      }
      if (status === 409) return route.fulfill({
        status, headers: { "X-RC-Conflict": "tracks" }, json: { detail: "Changed during measurement" },
      });
      const response = await route.fetch();
      await route.fulfill({ response, headers: { ...response.headers(), [version]: "replacement" } });
    }, { times: 1 });
    await page.locator(".actRun .actOpen").first().click();
    const alert = page.locator(".report-refresh");
    const message = empty ? "Calibration changed. Reopen this Run before editing." : conflict;
    await alert.getByText(message, { exact: true }).waitFor();
    assert.equal(await button(alert, "Refresh report").count(), 0);
    await button(alert, "Back to runs").click();
    await page.locator(".actRun .actOpen").first().waitFor();
    page.off("request", watch);
    assert.deepEqual(reads, ["editor", "results"]);
  }
  console.log("A replaced report cannot silently rebase a calibration refresh or trigger another save.");
}

export async function checkReportConflict(page, origin) {
  const loaded = await open(page, origin);
  const [car] = (await loaded.json()).result.cars;
  const original = loaded.headers()[version];
  const peer = await page.context().browser().newPage();
  peer.setDefaultTimeout(8500);
  try {
    const box = page.getByLabel("Name of car " + car.id, { exact: true });
    const cars = button(page.locator("nav.stepper"), "Cars");
    const report = page.locator("[data-analysis-desk]");
    async function reopen(expected) {
      // Use the same in-memory draft map. Reloading the whole page would clear it.
      await button(page, "Back to runs").click();
      const loadedAgain = page.waitForResponse(loaded.url());
      await page.locator(".actRun .actOpen").first().click();
      if (expected === car.name) {
        const warning = page.getByRole("alert").filter({ hasText: "Your draft could not be restored." });
        await warning.waitFor();
        await button(warning, "Dismiss").click();
        await warning.waitFor({ state: "hidden" });
      }
      await button(report, "Tracking").click();
      assert.equal(await box.inputValue(), expected);
      await button(page, "Analysis report").click();
      await button(report, "All tools").click();
      return (await loadedAgain).headers()[version];
    }
    await cars.click();
    await box.fill("Pending selection");
    await box.press("Enter");
    assert.equal(await reopen("Pending selection"), original);

    const other = await open(peer, origin);
    assert.equal(other.url(), loaded.url());
    assert.equal(other.headers()[version], original);
    // Return to the original name. The car number, name and saved box now match.
    const changed = await rename(peer, "Other window");
    const restored = await rename(peer, car.name);
    const rejected = await rename(page, "Unsent name");
    assert.equal(rejected.status(), 409, "An older window overwrote the newer report");
    assert.equal(rejected.headers()["x-rc-conflict"], "tracks");
    assert.ok(original);
    assert.ok(changed.ok() && restored.ok());
    assert.equal(changed.request().headers()[version], original);
    assert.equal(restored.request().headers()[version], changed.headers()[version]);
    const latest = restored.headers()[version];
    assert.ok(latest && latest !== original);
    assert.equal(rejected.request().headers()[version], original);
    await dialog(page).getByText(conflict, { exact: true }).waitFor();
    assert.equal(await input(page).inputValue(), "Unsent name");
    assert.equal(await selected(page).innerText(), car.name);
    await button(dialog(page), "Cancel").click();

    // Validate the outgoing stale version without ever starting a tracking job.
    await page.route("**/api/videos/*/track", (route) =>
      route.fulfill({ status: 409, json: { detail: conflict } }));
    await cars.click();
    assert.equal(await box.inputValue(), "Pending selection");
    page.once("dialog", (d) => d.accept());
    const submitted = page.waitForRequest("**/api/videos/*/track");
    await button(page, "Follow 1 car").click();
    assert.equal((await submitted).headers()[version], original);
    await page.getByText(conflict, { exact: true }).waitFor();

    assert.equal(await box.inputValue(), "Pending selection");
    assert.equal(await reopen(car.name), latest);
    assert.equal(await selected(page).innerText(), car.name);
    const fresh = await rename(page, "Fresh window");
    assert.equal(fresh.request().headers()[version], latest);
    assert.ok(fresh.ok());
    assert.ok((await rename(page, car.name)).ok());
    console.log("Two windows rejected stale edits and reopened the same car with a fresh version.");
  } finally {
    await peer.close();
    const current = await page.request.get(loaded.url().replace(/editor$/, "results"));
    if ((await current.json()).cars[0].name !== car.name) {
      const token = current.headers()[version];
      const restored = await page.request.patch(loaded.url().replace(/editor$/, "cars/" + car.id), {
        headers: token ? { [version]: token } : {},
        data: { name: car.name },
      });
      assert.ok(restored.ok());
    }
  }
}
