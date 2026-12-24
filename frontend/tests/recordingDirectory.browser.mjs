import assert from "node:assert/strict";
import { chromium } from "playwright-core";

const origin = process.argv[2];
assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);
const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const [session] = await (await page.request.get(origin + "/api/activities")).json();
  const [run] = session.runs;
  const [link] = run.sources;
  const directory = origin + "/api/practice/" + session.id + "/identities";
  const url = origin + `/api/activities/${session.id}/runs/${run.id}/sources/${link.id}/assignments`;
  const before = await (await page.request.get(url)).json();
  const saved = await page.request.patch(url, {
    data: {
      tracks_version: before.tracks_version,
      changes: [{ track: before.tracks[0].id, revision: 0, vehicle: null }],
      new_name: "Copper",
    },
  });
  assert.ok(saved.ok());
  const [original] = (await saved.json()).identities;
  const button = (name) => page.getByRole("button", { name, exact: true });
  const toggle = page.getByText("Vehicle library", { exact: true });
  const target = page.locator(".vlTarget");
  await page.goto(origin);
  await toggle.click();
  await target.getByText("Copper", { exact: true }).waitFor();
  assert.equal(await page.locator(".vlTile,.vlHistory,.vlLearn,.photoArchive").count(), 0);
  assert.doesNotMatch(await target.innerText(), /0 laps/);
  await button("Edit identity").click();
  const name = page.getByLabel("Car name", { exact: true });
  await name.fill("Indigo");
  const peer = await browser.newPage();
  try {
    await peer.goto(origin);
    await peer.getByText("Vehicle library", { exact: true }).click();
    await peer.getByRole("button", { name: "Edit identity" }).click();
    await peer.getByLabel("Car name", { exact: true }).fill("Violet");
    await peer.getByRole("button", { name: "Save identity" }).click();
    await peer.locator(".vlTarget").getByText("Violet", { exact: true }).waitFor();
  } finally {
    await peer.close();
  }
  const sharing = page.locator('input[name="cross_session"]');
  await sharing.check();
  await button("Save identity").press("Enter");
  await button("Refresh library").click();
  await target.getByText("Violet", { exact: true }).waitFor();
  await page.getByRole("alert").getByText("Indigo", { exact: true }).waitFor();
  assert.equal(await button("Save identity").count(), 0);
  await button("Review edit").press("Enter");
  assert.equal(await name.inputValue(), "Indigo");
  assert.equal(await sharing.isChecked(), false);
  assert.equal((await (await page.request.get(url)).json()).identities[0].name, "Violet");
  await button("Save identity").press("Enter");
  await target.getByText("Indigo", { exact: true }).waitFor();
  const [renamed] = (await (await page.request.get(url)).json()).identities;
  assert.deepEqual(renamed, { ...original, name: "Indigo" });
  await page.reload();
  await toggle.click();
  await target.getByText("Indigo", { exact: true }).waitFor();
  await button("New identity").click();
  await page.getByLabel("Car name", { exact: true }).fill("Track");
  await page.route(directory, (route) => route.fulfill({ status: 503,
    json: { detail: "Library temporarily unavailable" } }), { times: 1 });
  await button("Save identity").click();
  await button("Refresh library").click();
  await button("Save identity").and(page.locator(":enabled")).waitFor();
  assert.equal(await name.inputValue(), "Track");
  await button("Save identity").click();
  await target.getByText("Track", { exact: true }).waitFor();
  const summary = await (await page.request.get(directory + "/summary")).json();
  assert.deepEqual(summary, { cars: 2, stints: 0 });
  await page.setViewportSize({ width: 360, height: 800 });
  await button("简体中文").click();
  await target.getByText("Track", { exact: true }).waitFor();
  await page.getByText("车辆身份库", { exact: true }).waitFor();
  assert.ok(await page.locator(".vlDirectory").evaluate((el) => el.scrollWidth <= el.clientWidth));
  assert.deepEqual(errors, []);
  console.log("Recording-only identity creation, rename, reopen and narrow layout passed.");
} finally {
  await browser.close();
}
