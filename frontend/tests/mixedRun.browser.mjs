import assert from "node:assert/strict";
import { chromium } from "playwright-core";
import { checkRunReplay } from "./runReplay.browser.mjs";

const origin = process.argv[2];
assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);
const browser = await chromium.launch({ channel: "chrome" });
const errors = [];
try {
  const a = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  const b = await browser.newPage({ viewport: { width: 360, height: 800 } });
  const sessions = await (await a.request.get(origin + "/api/activities")).json();
  await checkRunReplay(browser, origin, sessions);
  const owner = sessions.find((s) => s.name === "Morning");
  const run = owner.runs[0];
  const [front, side] = run.sources;
  const url = origin + `/api/activities/${owner.id}/runs/${run.id}/results`;
  const read = async () => (await a.request.get(url)).json();
  const button = (page, name) => page.getByRole("button", { name, exact: true });
  const picker = (page) => page.locator(".runResultChoice select");
  const rows = (page) => page.locator(".runSummary tbody tr");
  const selected = (page) => page.locator('.runLaps button[aria-pressed="true"]');
  const panel = (page) => page.locator("details.vehicleAssignments");
  const vehicles = origin + "/api/activities/" + owner.id + "/vehicles?source=";
  const directory = vehicles + side.id;
  async function delayedWrite(page, path, action, back = "Back to runs") {
    const held = Promise.withResolvers();
    const release = Promise.withResolvers();
    await page.route(path, async (route) => {
      assert.ok(["PUT", "PATCH"].includes(route.request().method()));
      held.resolve();
      await release.promise;
      await route.continue();
    }, { times: 1 });
    if (typeof action === "function") await action();
    else await button(page, action).press("Enter");
    await held.promise;
    try {
      assert.ok(await page.locator(".backToRuns").isDisabled(), "Cannot leave during a pending write");
      if (await page.locator("dialog.lapReview[open]").count()) {
        await page.keyboard.press("Escape");
        assert.ok(await button(page, "Close").isDisabled());
      }
      if (back === "Back to runs") assert.ok(await picker(page).isDisabled());
      await page.getByText("Saving…", { exact: true }).waitFor();
    } finally {
      release.resolve();
    }
  }
  for (const page of [a, b]) {
    page.setDefaultTimeout(10000);
    page.on("pageerror", (err) => errors.push(err.message));
    await page.goto(origin);
    if (page === b) await page.getByLabel("Choose a session").selectOption(owner.id);
    else await page.locator(".sessionRail .actPick").filter({ hasText: "Morning" }).click();
    await button(page, "Open run").click();
    await rows(page).nth(1).waitFor();
    assert.equal(await picker(page).inputValue(), "live");
    assert.deepEqual(await rows(page).locator("td:nth-child(2)").allTextContents(), ["1", "1"]);
  }
  const liveDirectory = vehicles + "live";
  const review = (page) => page.getByRole("dialog", { name: "Review identity" });
  const car = (page) => review(page).getByRole("combobox");
  const journal = origin + "/api/practice/" + owner.id + "/runs/" + run.id;
  const metrics = url.replace(/results$/, "metrics?source=");
  const liveReads = [];
  a.on("request", (r) => {
    if (r.url().startsWith(journal + "/laps/") && /\/\d+$/.test(r.url())) liveReads.push(r.url());
  });
  for (const page of [a, b]) {
    await button(page, "Car 1").click();
    await page.locator(".runLaps section").nth(1).locator("button").click();
    await button(page, "Review identity").press("Enter");
    await car(page).and(page.locator(":focus")).waitFor();
    assert.equal(await car(page).locator(":checked").innerText(), "Car 2");
    assert.match(await review(page).innerText(), /Car 2 · 1 · 4.000 s/);
  }
  const dialogButton = (page, name) => button(review(page), name);
  assert.equal(await dialogButton(a, "Clear assignment").count(), 0, "A Stint always has a car");
  await dialogButton(a, "Confirm car").press("Enter");
  await dialogButton(a, "Undo").click();
  await dialogButton(a, "Confirm car").waitFor();
  await car(a).selectOption({ label: "Car 1" });
  await delayedWrite(a, liveDirectory, () => dialogButton(a, "Assign").press("Enter"));
  await a.locator(".runLegend").getByText("Car 1 · 2").waitFor();
  assert.equal(await selected(a).count(), 2);
  await car(a).and(a.locator(":focus")).waitFor();
  await car(b).selectOption({ label: "Car 1" });
  await dialogButton(b, "Assign").press("Enter");
  await button(b, "Reload").and(b.locator(":focus")).press("Enter");
  await b.locator(".runLegend").getByText("Car 1 · 2").waitFor();
  assert.ok(await review(b).evaluate((el) => el.scrollWidth <= el.clientWidth));
  await dialogButton(a, "Undo").click();
  await a.locator(".runLegend").getByText("Car 2 · 1").waitFor();
  assert.equal(liveReads.length, 2, "Regrouping Stints must preserve both original traces");
  assert.equal(await selected(a).count(), 2);
  for (const page of [a, b]) {
    await page.keyboard.press("Escape");
    await button(page, "Review identity").and(page.locator(":focus")).waitFor();
  }
  const liveSelection = await selected(a).locator("b").allTextContents();
  for (const [language, title, label] of [["简体中文", "核对归属", "车辆"], ["English", "Review identity", "Car"]]) {
    await button(a, language).click();
    await button(a, title).click();
    const dialog = a.getByRole("dialog", { name: title });
    assert.equal(await dialog.getByRole("combobox").locator(":checked").innerText(), label + " 2");
    assert.equal(await dialog.locator("strong").innerText(), label + " 2 · 1 · 4.000 s");
    assert.deepEqual(await a.locator(".runLegend span").allTextContents(), [label + " 1 · 1", label + " 2 · 1"]);
    await a.keyboard.press("Escape");
    assert.deepEqual(await selected(a).locator("b").allTextContents(), liveSelection);
    assert.equal(liveReads.length, 2, "Language changes must reuse both Live traces");
  }
  await button(b, "简体中文").click();
  await button(b, "核对归属").press("Enter");
  const narrow = b.getByRole("dialog", { name: "核对归属" });
  await button(narrow, "确认当前车辆").waitFor();
  assert.ok(await narrow.evaluate((el) => el.scrollWidth <= el.clientWidth));
  await button(narrow, "关闭").click();
  await button(b, "English").click();
  const frontReport = metrics + front.id;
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
  await b.route(metrics + "live", async (route) => {
    const saved = await (await route.fetch()).json();
    await route.fulfill({ json: { ...saved, open: true } });
  }, { times: 1 });
  await picker(b).selectOption("live");
  await button(b, "Car 1").click();
  assert.equal(await button(b, "Review identity").count(), 0, "A Run still timing elsewhere is read-only");
  await button(b, "Review identity").waitFor(); // The other window has now stopped timing.
  await picker(b).selectOption(side.id);
  await button(b, "Side").waitFor();
  await delayedWrite(b, url, "Use this result");
  await b.getByText("Current Run result").waitFor();
  assert.equal((await read()).adopted, side.id);
  await button(a, "Front").click();
  const lap = await selected(a).innerText();
  await button(a, "Use this result").press("Enter");
  await a.getByText(/Run results changed/).waitFor();
  assert.equal(await selected(a).innerText(), lap);
  await button(a, "Reload").and(a.locator(":focus")).waitFor();
  assert.equal((await read()).adopted, side.id);
  await button(a, "Reload").press("Enter");
  await button(a, "Use this result").and(a.locator(":enabled")).waitFor();
  assert.equal(await selected(a).innerText(), lap);
  const frontDirectory = vehicles + front.id;
  await a.route(frontDirectory, (route) => route.fulfill({ status: 503,
    json: { detail: "Directory unavailable" } }), { times: 1 });
  await picker(a).selectOption(side.id);
  await button(a, "Side").waitFor();
  await picker(a).selectOption(front.id);
  await button(a, "Front").waitFor();
  await panel(a).locator("summary").click();
  await a.getByText("Directory unavailable", { exact: true }).waitFor();
  assert.equal(await rows(a).count(), 1, "The confirmed summary survives a directory outage");
  assert.equal(await button(a, "Use this result").count(), 0);
  await button(a, "Reload").click();
  await button(a, "Front").waitFor();
  await picker(a).selectOption(side.id);
  await button(a, "Side").waitFor();
  await button(a, "Back to runs").click();
  await button(a, "Open run").click();
  await button(a, "Side").waitFor();
  assert.equal(await picker(a).inputValue(), side.id);
  let traceReads = 0;
  a.on("request", (r) => {
    if (r.url().includes("/sources/" + side.id + "/laps/")) traceReads++;
  });
  await button(a, "Side").click();
  await a.locator(".runPath path").waitFor();
  await panel(a).locator("summary").click();
  await panel(a).getByRole("checkbox").check();
  await panel(a).getByRole("combobox").selectOption({ label: "Car 2" });
  await panel(a).locator("summary").click();
  await button(a, "Review identity").press("Enter");
  await car(a).and(a.locator(":focus")).waitFor();
  assert.match(await review(a).innerText(), /#7 · Side/);
  await car(a).selectOption({ label: "Car 1" });
  await a.route(directory, (route) => route.fulfill({ status: 503,
    json: { detail: "Assignment unavailable" } }), { times: 1 });
  await dialogButton(a, "Assign").press("Enter");
  await a.getByText("Assignment unavailable").waitFor();
  await button(a, "Reload").and(a.locator(":focus")).press("Enter");
  await dialogButton(a, "Assign").and(a.locator(":enabled")).waitFor();
  assert.equal(await selected(a).innerText(), lap);
  assert.equal(await car(a).locator(":checked").innerText(), "Car 1");
  await delayedWrite(a, directory, () => dialogButton(a, "Assign").press("Enter"));
  await a.locator(".runLegend").getByText(/Car 1/).waitFor();
  await dialogButton(a, "Undo").click();
  await a.locator(".runLegend").getByText(/Side/).waitFor();
  await car(a).selectOption({ label: "Car 1" });
  await dialogButton(a, "Assign").click();
  await a.locator(".runLegend").getByText(/Car 1/).waitFor();
  await button(a, "Close").click();
  await button(a, "Review identity").and(a.locator(":focus")).waitFor();
  await panel(a).locator("summary").click();
  assert.ok(await panel(a).getByRole("checkbox").isChecked());
  assert.equal(await panel(a).getByRole("combobox").locator(":checked").innerText(), "Car 2");
  // The lap dialog saved three newer revisions under the open panel's original selection.
  for (const action of ["Assign", "Clear assignment", "Undo"])
    assert.ok(await button(panel(a), action).isDisabled(), action + " requires review after a peer edit");
  const recordedSelection = await selected(a).locator("b").innerText();
  for (const [language, label] of [["简体中文", "车辆"], ["English", "Car"]]) {
    await button(a, language).click();
    assert.equal(await a.locator(".runLegend span").innerText(), label + " 1 · 2");
    assert.equal(await panel(a).locator("label b").innerText(), label + " 1");
    assert.equal(await panel(a).getByRole("combobox").locator(":checked").innerText(), label + " 2");
    assert.equal(await selected(a).locator("b").innerText(), recordedSelection);
  }
  const current = async () => (await (await a.request.get(directory)).json()).entries;
  const reviewed = await current();
  await button(panel(a), "Use current assignments").press("Enter");
  assert.ok(await button(panel(a), "Assign").isEnabled());
  assert.deepEqual(await current(), reviewed, "Review must never submit a pending change");
  assert.equal(traceReads, 1, "Editing identity must reuse the selected lap");
  assert.equal(await selected(a).innerText(), lap);
  await button(a, "Overview").click();
  await button(a, "Car 1").waitFor();
  assert.equal(await rows(a).locator("td:nth-child(2)").innerText(), "2");
  const average = await rows(a).locator("td:nth-child(5)").innerText();
  assert.match(average, /^\d+\.\d{3}$/);
  await button(a, "Back to runs").click();
  await a.locator(".sessionDashboard > summary").click();
  const summary = a.locator(".dashCar > summary");
  await summary.getByText("Car 1", { exact: true }).waitFor();
  await button(a, "简体中文").click();
  await summary.getByText("车辆 1", { exact: true }).waitFor();
  await button(a, "English").click();
  assert.equal(await summary.count(), 1, "The original Live stints must not be counted again");
  assert.equal(await summary.locator(".dashBest").evaluate((el) => el.lastChild.textContent), "8.001");
  assert.equal(await summary.locator(":scope > span").last().evaluate((el) => el.lastChild.textContent), average);
  await button(a, "Open run").click();
  await button(a, "Car 1").waitFor();
  await panel(a).locator("summary").click();
  await panel(a).getByRole("checkbox").check();
  await button(panel(a), "Undo").click();
  await button(a, "Side").waitFor();
  assert.equal((await read()).adopted, side.id);
  await button(a, "Back to runs").click();
  // A selected source can still be waiting for its published summary.
  const beforeRecovery = await read();
  // Another window has already replaced the setup in the initial Run list.
  await a.route(url, (route) => route.fulfill({ json: { ...beforeRecovery,
    results: beforeRecovery.results.map((r) => r.id === side.id
      ? { ...r, revision: r.revision.split(".")[0] + ".stale" } : r),
  } }), { times: 1 });
  await button(a, "Open run").click();
  await button(a, "Reload").click();
  await button(a, "Side").waitFor();
  assert.equal((await read()).version, beforeRecovery.version);
  await button(a, "Back to runs").click();
  await a.route(url, async (route) => {
    await route.fulfill({ json: { ...beforeRecovery, publication: "pending" } });
  }, { times: 1 });
  await a.route(metrics + side.id, (route) =>
    route.fulfill({ status: 503, json: { detail: "Publication temporarily unavailable" } }), { times: 1 });
  await button(a, "Open run").click();
  await a.getByText("Timing summary pending.").waitFor();
  assert.equal(await a.getByText("Current Run result").count(), 0);
  await button(a, "Retry").click();
  await a.getByText("Current Run result").waitFor();
  assert.equal(await button(a, "Use this result").count(), 0);
  assert.equal((await read()).version, beforeRecovery.version, "A publication retry cannot change adoption");
  await button(a, "Back to runs").click();
  // A delayed publication read must not overwrite a later explicit adoption.
  const held = Promise.withResolvers(), release = Promise.withResolvers();
  await a.route(url, async (route) => {
    const response = await route.fetch();
    held.resolve();
    await release.promise;
    await route.fulfill({ response });
  }, { times: 1 });
  await a.route(url, (route) => route.fulfill({ json: { ...beforeRecovery, publication: "pending" } }), { times: 1 });
  await button(a, "Open run").click();
  await held.promise;
  try {
    await picker(a).selectOption(front.id);
    await button(a, "Front").waitFor();
    const canceled = a.waitForEvent("requestfailed", (r) => r.url() === url && r.method() === "GET");
    await button(a, "Use this result").click();
    await a.getByText("Current Run result").waitFor();
    await canceled;
    assert.equal((await read()).adopted, front.id);
  } finally {
    release.resolve();
  }
  await button(a, "Back to runs").click();
  // The same lock also covers Run data over the editor's mounted player.
  await a.locator(`button[data-link-id="${side.id}"]`).click();
  const desk = a.locator("[data-analysis-desk]");
  assert.equal(await desk.locator(".runSummary tbody td:nth-child(5)").innerText(), average,
    "The desk, Run data and the Session dashboard share one average");
  await button(desk, "Run data").click();
  await button(a, "Side").waitFor();
  await panel(a).locator("summary").click();
  await panel(a).getByRole("checkbox").check();
  await panel(a).getByRole("combobox").selectOption({ label: "Car 1" });
  await delayedWrite(a, directory, "Assign", "Back to replay");
  await button(a, "Car 1").waitFor();
  // A failed creation keeps the draft. Only a confirmed write selects the saved identity.
  const identity = panel(a).getByRole("combobox");
  const assign = button(panel(a), "Assign");
  const name = panel(a).getByLabel("Car name");
  await identity.selectOption({ label: "New identity" });
  await name.fill("Side racer");
  await a.route(directory, (route) => route.fulfill({ status: 503,
    json: { detail: "Creation unavailable" } }), { times: 1 });
  await assign.click();
  await a.getByText("Creation unavailable", { exact: true }).waitFor();
  await button(a, "Reload").click();
  await assign.and(a.locator(":enabled")).waitFor();
  assert.equal(await name.inputValue(), "Side racer");
  assert.ok(await panel(a).getByRole("checkbox").isChecked());
  assert.ok(await button(a, "Car 1").isVisible());
  const saved = a.waitForResponse((r) => r.url() === directory && r.request().method() === "PATCH");
  await assign.click();
  const { identities, entries } = await (await saved).json();
  const created = identities.filter((v) => v.name === "Side racer");
  assert.equal(created.length, 1);
  assert.equal(entries.find((car) => car.id.endsWith("/7")).vehicle_id, created[0].id);
  await button(a, "Side racer").waitFor();
  await identity.and(a.locator(":enabled")).waitFor();
  assert.equal(await identity.inputValue(), created[0].id);
  assert.equal(await name.count(), 0);
  assert.ok(await assign.isDisabled());
  await identity.selectOption({ label: "Car 1" });
  assert.ok(await assign.isEnabled());
  await identity.selectOption(created[0].id);
  assert.ok(await assign.isDisabled(), "Re-selecting the assigned car cannot create another revision");
  await button(a, "Back to replay").click();
  await button(desk, "Run data").and(a.locator(":focus")).waitFor();
  assert.equal(await b.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  // The driver chose a recording. Losing all track files must not select Live.
  const session = await (await b.request.get(origin + "/api/activities/" + owner.id)).json();
  assert.equal(session.runs[0].has_choice, true);
  for (const source of session.runs[0].sources) source.tracked = false;
  // Start from a stale catalogue that predates the other window's adoption.
  await b.route(origin + "/api/activities", (r) => r.fulfill({ json: [{
    ...session, runs: [{ ...session.runs[0], sources: [], has_choice: false }],
  }] }), { times: 1 });
  await b.reload();
  await b.route(url, (route) => route.fulfill({ status: 503, json: { detail: "Busy" } }), { times: 1 });
  await button(b, "Open run").click();
  await button(b, "Reload").click();
  await picker(b).and(b.locator(":focus")).waitFor();
  assert.equal(await picker(b).inputValue(), front.id);
  await button(b, "Front").click();
  assert.deepEqual(await b.locator(".runReplay select option").evaluateAll((options) =>
    options.map((option) => option.value)), ["", front.id, side.id]);
  await button(b, "Back to runs").click();
  // An older catalogue can also predate the second camera and Live timing.
  await b.route(origin + "/api/activities", (r) => r.fulfill({ json: [{
    ...session, runs: [{ ...session.runs[0], timing: false, has_choice: false, sources: [side] }],
  }] }), { times: 1 });
  await b.reload();
  await button(b, "Open run").click();
  await picker(b).waitFor();
  assert.equal(await picker(b).inputValue(), front.id);
  await button(b, "Back to runs").click();
  const currentIndex = await read();
  for (const live of [true, false]) {
    await b.route(url, (r) => r.fulfill({ json: {
      ...currentIndex, adopted: null, publication: "review",
      results: live ? currentIndex.results.filter((result) => result.kind === "live") : [],
    } }), { times: 1 });
    await button(b, "Open run").click();
    await b.getByText(/The chosen result changed or is unavailable/).waitFor();
    assert.equal(await rows(b).count(), 0);
    if (live) {
      assert.equal(await picker(b).inputValue(), "");
      await picker(b).selectOption("live");
      await rows(b).first().waitFor();
      await button(b, "Use this result").waitFor();
    } else {
      assert.equal(await picker(b).count(), 0);
      await b.getByText(/Return to the Run list/).waitFor();
    }
    await button(b, "Back to runs").click();
    await button(b, "Open run").and(b.locator(":focus")).waitFor();
    assert.equal((await read()).adopted, front.id);
  }
  assert.deepEqual(errors, []);
  console.log("Two-window Run result preview, selection, conflict and reopen passed.");
} finally {
  await browser.close();
}
