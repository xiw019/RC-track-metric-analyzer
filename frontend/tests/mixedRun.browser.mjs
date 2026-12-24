import assert from "node:assert/strict";
import { chromium } from "playwright-core";

const origin = process.argv[2];
assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);
const browser = await chromium.launch({ channel: "chrome" });
const errors = [];
try {
  const a = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  const b = await browser.newPage({ viewport: { width: 360, height: 800 } });
  const sessions = await (await a.request.get(origin + "/api/activities")).json();
  const owner = sessions.find((s) => s.name === "Morning");
  const run = owner.runs[0];
  const [front, side] = run.sources;
  const url = origin + `/api/activities/${owner.id}/runs/${run.id}/results`;
  const read = async () => (await a.request.get(url)).json();
  const button = (page, name) => page.getByRole("button", { name, exact: true });
  const picker = (page) => page.locator(".runResultChoice select");
  const rows = (page) => page.locator(".runSummary tbody tr");
  for (const page of [a, b]) {
    page.setDefaultTimeout(10000);
    page.on("pageerror", (err) => errors.push(err.message));
    await page.goto(origin);
    if (page === b) await page.getByLabel("Choose a session").selectOption(owner.id);
    else await page.locator(".sessionRail .actPick").filter({ hasText: "Morning" }).click();
    await button(page, "Run data").click();
    await rows(page).nth(1).waitFor();
    assert.equal(await picker(page).inputValue(), "live");
    assert.deepEqual(await rows(page).locator("td:nth-child(2)").allTextContents(), ["1", "1"]);
  }
  const frontReport = "**/sources/" + front.id + "/report";
  await a.route(frontReport, (route) => route.fulfill({ status: 503,
    json: { detail: "Preview unavailable" } }), { times: 1 });
  await picker(a).selectOption(front.id);
  await a.getByText("Preview unavailable").waitFor();
  assert.equal(await button(a, "Use this result").count(), 0);
  assert.equal((await read()).adopted, "live");
  await button(a, "Retry").click();
  await button(a, "Front").waitFor();
  assert.equal(await rows(a).count(), 1);
  assert.equal(await rows(a).locator("td:nth-child(2)").innerText(), "2");
  assert.equal((await read()).adopted, "live");
  await picker(b).selectOption(side.id);
  await button(b, "Side").waitFor();
  await button(b, "Use this result").click();
  await b.getByText("Current Run result").waitFor();
  assert.equal((await read()).adopted, side.id);
  await button(a, "Use this result").click();
  await a.getByText(/Run results changed/).waitFor();
  assert.equal((await read()).adopted, side.id);
  await button(a, "Reload").click();
  await button(a, "Side").waitFor();
  await button(a, "Back to runs").click();
  await button(a, "Run data").click();
  await button(a, "Side").waitFor();
  assert.equal(await picker(a).inputValue(), side.id);
  const panel = (page) => page.locator(".recordedAssignments");
  await panel(a).locator("summary").click();
  await panel(a).getByRole("checkbox").check();
  await panel(a).getByRole("combobox").selectOption({ label: "Car 1" });
  await button(a, "Assign").click();
  await button(a, "Car 1").waitFor();
  assert.equal(await rows(a).locator("td:nth-child(2)").innerText(), "2");
  await button(a, "Back to runs").click();
  await button(a, "Run data").click();
  await button(a, "Car 1").waitFor();
  await panel(a).locator("summary").click();
  await panel(a).getByRole("checkbox").check();
  await button(a, "Undo").click();
  await button(a, "Side").waitFor();
  assert.equal((await read()).adopted, side.id);
  assert.equal(await b.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  assert.deepEqual(errors, []);
  console.log("Two-window Run result preview, selection, conflict and reopen passed.");
} finally {
  await browser.close();
}
