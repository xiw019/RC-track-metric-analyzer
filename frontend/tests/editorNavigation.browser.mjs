import assert from "node:assert/strict";

// Both Runs share Oval.avi. Only Warmup has a saved result.
export async function checkEditorNavigation({
  page,
  frame,
  button,
  run,
  switcher,
}) {
  const start = page.getByLabel("Analysis start time", { exact: true });
  const end = page.getByLabel("Analysis end time", { exact: true });
  const slider = page.getByRole("slider", { name: "Playback position" });
  const car = button("Stop following Amber", page);

  async function enterWarmup() {
    await button("Back to runs", page).press("Enter");
    await button("Open run", run("Warmup"))
      .and(page.locator(":enabled"))
      .press("Enter");
    await button("Tracking", frame).press("Enter");
    await car.waitFor();
    await button("Cars", page.locator("nav.stepper"))
      .and(page.locator('[aria-current="step"]:focus'))
      .waitFor();
    assert.equal(await slider.inputValue(), "0");
  }

  await slider.fill("120");
  await slider.press("i");
  await enterWarmup();
  assert.equal(await end.inputValue(), "00:02.250");
  await slider.fill("40");
  await slider.press("o");
  await slider.fill("20");
  const cancel = page.waitForEvent("dialog").then(async (dialog) => {
    await dialog.dismiss();
    assert.equal(dialog.type(), "confirm");
    assert.match(dialog.message(), /^Moving the start clears/);
  });
  await Promise.all([cancel, slider.press("i")]);
  assert.equal(await slider.inputValue(), "20");
  assert.equal(await start.inputValue(), "00:00.000");
  assert.equal(await end.inputValue(), "00:02.000");
  assert.ok(await car.isVisible());

  await button("Analysis report", page).press("Enter");
  await switcher.selectOption({ label: "Thursday Practice / Test tires" });
  await start.waitFor();
  assert.equal(await start.inputValue(), "00:06.000");
  assert.equal(await end.inputValue(), "00:10.000");
  assert.equal(await slider.inputValue(), "120");
  assert.ok(await car.isHidden());

  await enterWarmup();
  assert.equal(await start.inputValue(), "00:00.000");
  assert.equal(await end.inputValue(), "00:02.000");
  console.log(
    "Both Runs recovered their own editor ranges after cancellation and keyboard return.",
  );
}
