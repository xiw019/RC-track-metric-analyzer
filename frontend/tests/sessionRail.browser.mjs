import assert from "node:assert/strict";

export async function checkSessionRail(page, origin) {
  const url = origin + "/api/activities";
  const sessions = await (await page.request.get(url)).json();
  const [first] = sessions;
  const response = await page.request.post(url, {
    data: { name: "Evening sprint", date: first.date },
  });
  assert.equal(response.status(), 201);
  const added = await response.json();
  const rail = page.locator(".sessionRail");
  const rows = rail.locator(".actPick");
  const search = rail.getByRole("searchbox");
  const picker = rail.getByLabel("Choose a session");
  const resize = (width) => page.setViewportSize({ width, height: 800 });

  await resize(681);
  await page.goto(origin);
  await search.waitFor();
  assert.equal(await rail.locator("select").count(), 0);
  assert.equal(await rows.count(), sessions.length + 1);
  await search.fill("sprint");
  await rows.click();
  await page.getByRole("heading", { name: added.name, exact: true }).waitFor();
  await page.getByRole("button", { name: "Edit session", exact: true }).click();
  const draft = page.getByLabel("Session name", { exact: true });
  await draft.fill("Unsaved edit");

  await resize(680);
  await picker.waitFor();
  assert.equal(await rail.locator("input, .actPick").count(), 0);
  assert.equal(await picker.locator("option").count(), sessions.length + 1);
  assert.equal(await picker.inputValue(), added.id);
  assert.ok(await picker.isDisabled());
  await resize(681);
  await search.waitFor();
  assert.equal(await search.inputValue(), "sprint");
  assert.ok(await rows.isDisabled());
  assert.equal(await rows.getAttribute("aria-pressed"), "true");
  assert.equal(await draft.inputValue(), "Unsaved edit");
  assert.ok(await draft.evaluate((input) => input === document.activeElement));
  await draft.press("Escape");

  // A desktop filter must not prevent switching to a different Session on mobile.
  await resize(680);
  await picker.selectOption(first.id);
  await page.getByRole("heading", { name: first.name, exact: true }).waitFor();
  await resize(681);
  await search.waitFor();
  assert.equal(await search.inputValue(), "sprint");
  assert.equal(await rows.getAttribute("aria-pressed"), "false");
  await search.fill("");
  const active = rail.getByRole("button", { pressed: true });
  await active.getByText(first.name, { exact: true }).waitFor();

  await search.fill("sprint");
  await rows.click();
  await page.getByRole("button", { name: "Edit session", exact: true }).click();
  await draft.fill("Evening practice");
  await page.getByRole("button", { name: "Save changes", exact: true }).click();
  await active.getByText("Evening practice", { exact: true }).waitFor();
  assert.equal(await search.inputValue(), "");
}
