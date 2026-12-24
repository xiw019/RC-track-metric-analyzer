import assert from "node:assert/strict";

export async function checkVehicleConflict(page, origin) {
  const sessions = await (await page.request.get(origin + "/api/activities")).json();
  const session = sessions.find((s) => s.name === "Club practice");
  const url = origin + "/api/practice/" + session.id + "/identities";
  const button = (name) => page.getByRole("button", { name, exact: true });
  const [first, , other] = (await (await page.request.get(url)).json()).entries;
  async function move(row, target) {
    const response = await page.request.patch(url, { data: { changes: [{
      stint: row.id, previous: row.vehicle, revision: row.corrections.length, target,
    }] } });
    assert.equal(response.status(), 200);
    return response;
  }

  await page.goto(origin);
  await page.locator(".sessionRail .actPick").filter({ hasText: session.name }).click();
  await page.getByText("Vehicle library", { exact: true }).click();
  await page.getByLabel("Filter by car").selectOption(first.vehicle_id);
  await page.locator(".vlTile").first().click();
  await button("New identity").click();
  await page.getByLabel("Car name", { exact: true }).fill("Coral");
  await move(first, other.vehicle_id);
  await button("Save identity").click();
  await page.getByText(/Selected stints changed/).waitFor();
  assert.equal(await page.locator('.vlTile[aria-pressed="true"]').count(), 0);
  assert.equal(await button("Clear selection").count(), 0);
  assert.equal(await page.getByLabel("Filter by car").inputValue(), "");

  // Simulate the second commit between a successful write and its directory read.
  await page.route(url, async (route) => {
    const response = await route.fetch();
    assert.equal(response.status(), 200);
    const [saved] = (await response.json()).entries;
    const latest = await move(saved, first.vehicle_id);
    await route.fulfill({ response: latest });
  }, { times: 1 });
  await page.locator(".vlTile").first().click();
  const coral = page.locator(".vlTarget").filter({ hasText: "Coral" });
  await coral.getByRole("button", { name: "Assign", exact: true }).click();
  await page.getByText(/Assignments changed again/).waitFor();
  assert.equal(await button("Undo assignment").count(), 0);
  const [latest] = (await (await page.request.get(url)).json()).entries;
  assert.equal(latest.vehicle_id, first.vehicle_id);
  assert.equal(latest.corrections.length, first.corrections.length + 3);
}
