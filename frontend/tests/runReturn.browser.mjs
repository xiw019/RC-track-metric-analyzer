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
    .frameLocator("iframe")
    .getByRole("button", { name: "Back to runs" });

  async function visit(next) {
    catalogue = { ...session, runs: [...earlier, initial] };
    await page.goto(origin);
    await page
      .getByRole("button", { name: "Open report" })
      .nth(1)
      .and(page.locator(":enabled"))
      .press("Enter");
    await back.waitFor();
    catalogue = { ...session, ...next };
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
}
