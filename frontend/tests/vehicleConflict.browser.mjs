import assert from "node:assert/strict";

export async function checkVehicleConflict(page, origin) {
  const sessions = await (await page.request.get(origin + "/api/activities")).json();
  const session = sessions.find((s) => s.name === "Club practice");
  const url = origin + "/api/practice/" + session.id + "/identities";
  const button = (name) => page.getByRole("button", { name, exact: true });
  const [first, , other] = (await (await page.request.get(url)).json()).entries;
  const english = "Car " + first.vehicle;
  const chinese = "车辆 " + first.vehicle;
  const action = "New car identity";
  for (const name of [english, chinese, action]) {
    const created = await page.request.post(url, { data: { name } });
    assert.equal(created.status(), 200);
  }
  async function move(row, target) {
    const response = await page.request.patch(url, { data: { changes: [{
      stint: row.id, previous: row.vehicle, revision: row.revision, target,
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
  // A closed macOS select ignores Home and opens a native menu that Chrome cannot drive.
  if (process.platform === "darwin") await picker.selectOption(named(english));
  else await picker.press("Home");
  assert.equal((await (await saved).json()).entries[0].vehicle_id, named(english));
  await button("Undo assignment").click();
  await page.getByText("Previous assignments restored.", { exact: true }).waitFor();
  assert.equal(await picker.inputValue(), first.vehicle_id);
}
