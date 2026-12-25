import assert from "node:assert/strict";

export async function checkSavedTiming(page, origin) {
  const list = origin + "/api/activities";
  const sessions = await (await page.request.get(list)).json();
  const owner = sessions.find((s) => s.runs.some((r) => r.timing));
  const run = owner.runs.find((r) => r.timing);
  // A playable link must stay locked even when its timing journal is available.
  run.sources = [
    { id: "b".repeat(24), name: "Race.mp4", available: true, tracked: true },
  ];
  const other = { ...owner, id: "d".repeat(24), name: "Morning", runs: [] };
  await page.route(list, (r) => r.fulfill({ json: [other, owner] }));
  const reads = [];
  page.on("request", (r) => {
    const path = new URL(r.url()).pathname;
    if (r.method() !== "GET" || /\/runs\/|\/live\/|\/video$|\/videos\//.test(path))
      reads.push([r.method(), path]);
  });
  const button = (name) => page.getByRole("button", { name, exact: true });
  const search = page.locator(".sessionRail").getByRole("searchbox");
  const selected = page.getByRole("heading", { name: owner.name, exact: true });
  const timing = page.locator(`[data-run-id="${run.id}"] [data-run-timing]`);
  const actions = page.getByRole("button", {
    name: /^(Edit |Delete |New |Add run|Live |Link video|Set up video|Open report|Move run|Trash|Track library)/,
    disabled: false,
  });
  for (const library of ["events", "track-library"]) {
    const url = origin + "/api/" + library;
    const failed = library === "track-library";
    const gate = Promise.withResolvers();
    await page.route(url, async (r) => {
      if (failed)
        return r.fulfill({ status: 503, json: { detail: "Tracks offline" } });
      await gate.promise;
      await r.continue();
    });
    await Promise.all([page.waitForRequest(url), page.goto(origin)]);
    await page
      .getByRole("heading", { name: other.name, exact: true })
      .waitFor();
    if (failed) await button("Reload").waitFor();
    await search.fill(owner.name);
    await page.locator(".sessionRail .actPick").click();
    await selected.waitFor();
    assert.deepEqual(await actions.allTextContents(), []);
    assert.equal(
      await page.locator(".activities input[type=file]:enabled").count(),
      0,
    );
    await timing.press("Enter");
    await page.locator(".runSummary tbody tr").first().waitFor();
    await button("Lap Analysis").click();
    const laps = await page.locator(".runLaps").elementHandle();
    if (!failed) {
      const settled = page.waitForResponse(url);
      gate.resolve();
      await (await settled).finished();
    }
    await page.unroute(url);
    assert.equal(await button("Reload").count(), 0);
    assert.ok(await laps.evaluate((el) => el.isConnected));
    await button("Back to runs").click();
    await selected.waitFor();
    assert.ok(await timing.evaluate((el) => el === document.activeElement));
    assert.equal(await search.inputValue(), owner.name);
    if (failed) {
      await page
        .getByRole("alert")
        .filter({ hasText: "Tracks offline" })
        .waitFor();
      assert.deepEqual(await actions.allTextContents(), []);
      await button("Reload").press("Enter");
    }
    await button("Edit session").and(page.locator(":enabled")).waitFor();
    assert.ok(await button("Open report").isEnabled());
    assert.ok(await button("Live run").isEnabled());
    assert.ok(await timing.evaluate((el) => el === document.activeElement));
    assert.ok(await selected.isVisible());
    assert.equal(await search.inputValue(), owner.name);
    assert.deepEqual(reads.splice(0), [
      ["GET", `/api/activities/${owner.id}/runs/${run.id}/results`],
      ["GET", `/api/activities/${owner.id}/runs/${run.id}/metrics`],
    ]);
    await page.goto("about:blank");
  }

  // A missing catalogue cannot establish whether the driver has any Sessions.
  const welcome = page.getByRole("heading", {
    name: "Start your first session",
  });
  await page.route(
    list,
    (r) => r.fulfill({ status: 503, json: { detail: "Sessions offline" } }),
    { times: 1 },
  );
  await page.goto(origin);
  await button("Reload").waitFor();
  assert.equal(await welcome.count(), 0);
  await page.route(list, (r) => r.fulfill({ json: [] }), { times: 1 });
  await page.route(
    origin + "/api/events",
    (r) => r.fulfill({ status: 503, json: { detail: "Events offline" } }),
    { times: 1 },
  );
  await button("Reload").click();
  await welcome.waitFor();
  await button("Reload").waitFor();
  assert.ok(await button("New session").isDisabled());
  assert.deepEqual(reads, []);
}
