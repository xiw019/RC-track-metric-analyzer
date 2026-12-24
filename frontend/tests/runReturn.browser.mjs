import assert from "node:assert/strict";

export async function checkRunReturn(page, origin) {
  const url = origin + "/api/activities";
  const [session] = await (await page.request.get(url)).json();
  const [run] = session.runs;
  const [link] = run.sources;
  const other = { ...link, id: "b".repeat(24) };
  const earlier = Array.from({ length: 28 }, (_, i) => ({
    ...run,
    id: String(i).padStart(24, "0"),
    name: "Practice " + i,
    sources: [],
  }));
  const initial = { ...run, sources: [other, link] };
  let catalogue;
  await page.route(url, (route) => route.fulfill({ json: [catalogue] }));
  const back = page
    .locator("[data-analysis-desk]")
    .getByRole("button", { name: "Back to runs" });

  async function visit(next, events) {
    catalogue = { ...session, runs: [...earlier, initial] };
    await page.goto(origin);
    await page
      .getByRole("button", { name: "Open report" })
      .nth(1)
      .and(page.locator(":enabled"))
      .press("Enter");
    await back.waitFor();
    catalogue = { ...session, ...next };
    if (events) await page.route(origin + "/api/events", events, { times: 1 });
    await back.press("Enter");
    await page
      .getByRole("heading", { name: catalogue.name, exact: true })
      .waitFor();
  }

  async function focused(target) {
    await target.and(page.locator(":focus")).waitFor();
    const visible = await target.evaluate((el) => {
      const { top, bottom } = el.getBoundingClientRect();
      return top >= 0 && bottom <= innerHeight;
    });
    assert.ok(visible, "Return target outside the viewport");
  }

  // Both links display the same filename. Neither index survives the refresh.
  const renamed = { ...run, name: "Moved outing", sources: [link, other] };
  const row = page.locator(".actRun").filter({ hasText: renamed.name });
  await visit({ runs: [...earlier.slice(1), renamed, earlier[0]] });
  await focused(row.getByRole("button", { name: "Open report" }).first());

  await visit({ runs: [...earlier, { ...renamed, sources: [other] }] });
  await focused(row.getByRole("heading", { level: 3 }));

  await visit({ runs: earlier });
  await focused(page.getByRole("heading", { name: /^Runs 28$/ }));

  // A different Session must not inherit focus even if its Run IDs match.
  const id = "c".repeat(24);
  await page.route(
    origin + "/api/practice/" + id + "/identities/summary",
    (r) => r.fulfill({ json: { cars: 0, stints: 0 } }),
  );
  await visit({ id, name: "Other visit", runs: [initial] });
  assert.equal(await page.locator(".actRun :focus").count(), 0);

  // A plain catalogue response needs the editing libraries checked on return.
  const heading = row.getByRole("heading", { level: 3 });
  const report = row.locator(`[data-link-id="${link.id}"]`);
  const sources = row.locator("details > summary");
  const bodyFocused = () =>
    page.evaluate(() => document.activeElement === document.body);
  for (const mode of ["ready", "moved", "blur", "retry"]) {
    const gate = Promise.withResolvers();
    await visit({ runs: [...earlier, renamed] }, async (route) => {
      await gate.promise;
      if (mode === "retry")
        return route.fulfill({
          status: 503,
          json: { detail: "Events offline" },
        });
      await route.continue();
    });
    await focused(heading);
    assert.ok(await page.locator(".actStatus").evaluate((el) => {
      const { top, bottom } = el.getBoundingClientRect();
      return top >= 0 && bottom <= innerHeight;
    }));
    assert.ok(await report.isDisabled());
    if (mode === "moved" || mode === "blur") {
      await sources.focus();
      await focused(sources);
      if (mode === "blur") {
        await sources.blur();
        assert.ok(await bodyFocused());
      }
    }
    gate.resolve();
    if (mode === "retry") {
      await page.getByText("Events offline", { exact: true }).waitFor();
      await focused(heading);
      assert.ok(await report.isDisabled());
      const retry = page.getByRole("button", { name: "Reload" });
      assert.ok(await retry.evaluate((el) => {
        const { x, y, width, height } = el.getBoundingClientRect();
        return el.contains(document.elementFromPoint(x + width / 2, y + height / 2));
      }));
      await retry.press("Enter");
    }
    await report.and(page.locator(":enabled")).waitFor();
    if (mode === "blur") assert.ok(await bodyFocused());
    else await focused(mode === "moved" ? sources : report);
  }
}

// Use the real catalogue and a second client to change each library independently.
export async function checkLibraryReuse(page, origin) {
  const api = origin + "/api";
  const reads = [];
  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (["/api/activities", "/api/events", "/api/track-library"].includes(path))
      reads.push(path);
  });
  const button = (name) => page.getByRole("button", { name, exact: true });
  const open = button("Open report").and(page.locator(":enabled")).first();
  const back = page.locator("[data-analysis-desk]").getByRole("button", { name: "Back to runs" });
  const create = async (path, data) => {
    const response = await page.request.post(api + path, { data });
    assert.equal(response.status(), 201);
    return response.json();
  };
  const track = await create("/track-library", { name: "Club track" });
  const layouts = "/track-library/" + track.id + "/layouts";
  const layout = (await create(layouts, { name: "Oval layout" })).layouts[0];
  await page.goto(origin);
  await open.waitFor();
  assert.deepEqual(reads.splice(0).sort(), [
    "/api/activities", "/api/events", "/api/track-library",
  ]);

  for (const change of ["none", "events", "track-library"]) {
    await open.press("Enter");
    await back.waitFor();
    if (change === "events") await create("/events", { name: "New meeting" });
    if (change === "track-library")
      await create(layouts + "/" + layout.id + "/revisions", {
        outer: [[0, 0], [8, 0], [8, 4], [0, 4]],
      });
    await back.press("Enter");
    await open.and(page.locator(":focus")).waitFor();
    const expected = ["/api/activities"];
    if (change !== "none") expected.push("/api/" + change);
    assert.deepEqual(reads.splice(0), expected);
    if (change === "events") {
      await button("Edit session").click();
      assert.equal(await page.getByRole("option", { name: "New meeting" }).count(), 1);
      await page.keyboard.press("Escape");
    }
  }
  await button("Track library").click();
  await page.locator(".actPick").filter({ hasText: "Club track" }).click();
  await page.locator(".actMaps figcaption").filter({ hasText: /^v1$/ }).waitFor();
}
