import assert from "node:assert/strict";

export async function checkVehicleConflict(page, origin) {
  const sessions = await (await page.request.get(origin + "/api/activities")).json();
  const session = sessions.find((s) => s.name === "Club practice");
  const url = origin + "/api/activities/" + session.id + "/vehicles?source=live";
  const button = (name, scope = page) => scope.getByRole("button", { name, exact: true });
  const [first, , other] = (await (await page.request.get(url)).json()).entries;
  const english = "Car " + first.vehicle;
  const chinese = "车辆 " + first.vehicle;
  const action = "New identity";
  for (const name of [english, chinese, action]) {
    const created = await page.request.post(url, { data: { name } });
    assert.equal(created.status(), 200);
  }
  async function move(row, target) {
    const response = await page.request.patch(url, { data: { changes: [{
      car: row.id, revision: row.revision, vehicle: target,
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

  // Another window moves the Stint after this window saved it. Undo must not replace that decision.
  await page.locator(".vlTile").first().click();
  const coral = page.locator(".vlTarget").filter({ hasText: "Coral" });
  const written = page.waitForResponse((r) => r.url() === url && r.request().method() === "PATCH");
  await coral.getByRole("button", { name: "Assign", exact: true }).click();
  await move((await (await written).json()).entries[0], first.vehicle_id);
  await button("Undo assignment").click();
  await button("Refresh library").first().click();
  await page.locator(".vlTile").first().getByText(english, { exact: true }).waitFor();
  assert.equal(await button("Undo assignment").count(), 0);
  const [latest] = (await (await page.request.get(url)).json()).entries;
  assert.equal(latest.vehicle_id, first.vehicle_id);
  assert.equal(latest.revision, first.revision + 3);

  // A named car can have exactly the same label as this Session's generated number.
  await page.getByText("Practice history", { exact: true }).click();
  await page.locator(".vlHistory .actAssets > summary").first().click();
  const picker = page.locator(".vlHistory select");
  const option = (id) => picker.locator(`option[value="${id}"]`);
  const { identities } = await (await page.request.get(url)).json();
  const named = (name) => identities.find((car) => car.name === name).id;
  assert.equal(await option(first.vehicle_id).innerText(), english);
  assert.equal(await option(named(action)).innerText(), action + " · Vehicle library");
  assert.equal(await option(named(english)).innerText(), english + " · Vehicle library");
  assert.equal(await option(named(chinese)).innerText(), chinese);
  await button("简体中文").click();
  assert.equal(await option(first.vehicle_id).innerText(), chinese);
  assert.equal(await option(named(chinese)).innerText(), chinese + " · 车辆身份库");
  assert.equal(await option(named(action)).innerText(), action);
  assert.equal(await option(named(english)).innerText(), english);
  assert.equal(await picker.inputValue(), first.vehicle_id);
  await button("English").click();
  const saved = page.waitForResponse((r) => r.url() === url && r.request().method() === "PATCH");
  await picker.selectOption(named(english));
  await button("Assign", page.locator(".vlHistory")).click();
  assert.equal((await (await saved).json()).entries[0].vehicle_id, named(english));
  await button("Undo assignment").click();
  await page.getByText("Previous assignments restored.", { exact: true }).waitFor();
  assert.equal(await picker.inputValue(), first.vehicle_id);
}
