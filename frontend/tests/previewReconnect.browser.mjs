import assert from "node:assert/strict";

// The receiver may reconnect between a status read and a JPEG response.
export async function checkPreviewReconnect({
  page,
  home,
  button,
  read,
  expectMovingPreview,
  failProbe,
}) {
  const live = "**/api/live";
  const frames = "**/api/live/frame?*";
  const original = await read("live");
  const jpeg = await page.request.get(
    new URL("/api/live/frame", page.url()).href,
  );
  assert.equal(jpeg.headers()["x-preview-id"], original.preview_id);
  assert.equal(original.capture_id, original.preview_id);
  assert.equal(jpeg.headers()["x-rc-capture"], original.capture_id);
  const next = "b".repeat(24);
  const start = button("Start recording");
  const picture = home.locator(".livePicture");
  const commands = [];
  const watch = (request) => {
    const path = new URL(request.url()).pathname;
    if (/^\/api\/live\/(marks|record|track)$/.test(path))
      commands.push(request);
  };
  page.on("request", watch);
  async function locked() {
    await picture.waitFor({ state: "hidden" });
    assert.ok(await start.isDisabled());
    assert.ok(await button("Close").isEnabled());
    assert.equal(commands.length, 0);
  }

  // A manual capture only previews and records. It never offers track marks.
  await picture.waitFor();
  assert.equal(
    await home.locator(".liveTools, .liveGuide, .livePicture svg").count(),
    0,
  );
  let status = original;
  let frameId = next;
  await page.route(live, (route) => route.fulfill({ json: status }));
  await page.route(frames, (route) =>
    route.fulfill({
      response: jpeg,
      headers: { ...jpeg.headers(), "x-preview-id": frameId, "x-rc-capture": frameId },
    }),
  );
  // The frame changes first. Never draw it under the old preview's controls.
  await home.getByText("Waiting for the first frame…").waitFor();
  await locked();
  status = {
    ...original,
    state: "waiting",
    preview_id: next,
    capture_id: next,
    retrying_camera: true,
    error: "Camera disconnected. Retrying…",
  };
  await home.getByText("Reconnecting camera…").waitFor();
  assert.equal(
    await home
      .getByText(
        /Camera stopped|Close and choose a camera again|Camera disconnected. Retrying/,
      )
      .count(),
    0,
  );
  await locked();
  await button("简体中文", page).click();
  await home.getByText("正在重连摄像头…", { exact: true }).waitFor();
  await button("English", page).click();

  // The status changes first. Keep the canvas mounted but hide stale pixels.
  frameId = original.preview_id;
  status = { ...original, preview_id: next, capture_id: next };
  await home.getByText("Waiting for the first frame…").waitFor();
  await page.waitForResponse(
    (response) => response.headers()["x-preview-id"] === original.preview_id,
  );
  await locked();
  frameId = next;
  await picture.waitFor();
  await start.and(page.locator(":enabled")).waitFor();

  await page.unroute(frames);
  await page.unroute(live);
  await expectMovingPreview();
  // A second window closes this preview. Its request reaches the camera
  // only after the first window has started recording.
  const peer = await page.context().browser().newPage();
  const stop = "**/api/live/stop";
  const release = Promise.withResolvers();
  let attempts = 0;
  await peer.route(stop, async (route) => {
    attempts++;
    await release.promise;
    await route.continue();
  });
  await peer.goto(page.url());
  await peer.getByRole("button", { name: "Start recording", exact: true }).waitFor();
  const arrived = peer.waitForRequest(stop);
  await peer.getByRole("button", { name: "Close", exact: true }).click();
  const stale = await arrived;
  assert.equal(stale.headers()["x-rc-capture"], original.capture_id);
  assert.deepEqual(stale.postDataJSON(), { save: false });

  // A successful switch can lose its response. Don't show the old preview's
  // Close action while the recording state is unknown.
  const resume = Promise.withResolvers();
  await page.route(
    "**/api/live/record",
    async (route) => {
      const result = await route.fetch();
      assert.equal(result.status(), 200);
      await page.route(live, async (poll) => {
        await resume.promise;
        await poll.continue();
      });
      await failProbe(route);
    },
    { times: 1 },
  );
  await start.click();
  try {
    await home.locator(".liveCamera").getByText("Working…").waitFor();
    assert.equal(await start.count(), 0);
    assert.equal(await button("Close").count(), 0);
  } finally {
    resume.resolve();
  }
  await home.getByText("Recording video", { exact: true }).waitFor();
  await page.unroute(live);
  const recording = await read("live");
  assert.notEqual(recording.capture_id, original.capture_id);
  const rejected = peer.waitForResponse(stop);
  release.resolve();
  assert.equal((await rejected).status(), 409);
  await peer.getByText("Recording video", { exact: true }).waitFor();
  // The recording can cross the minimum duration between status reads.
  // Even a window still showing waiting must confirm a discard.
  await peer.route(live, (route) => route.fulfill({
    json: { ...recording, state: "waiting", can_save: false },
  }));
  await peer.getByText("Opening camera…", { exact: true }).waitFor();
  await button("Stop and save run").and(page.locator(":enabled")).waitFor();
  assert.ok((await read("live")).can_save);
  let prompt;
  peer.once("dialog", async (dialog) => {
    prompt = dialog.message();
    await dialog.dismiss();
  });
  await peer.getByRole("button", { name: "Discard", exact: true }).click();
  assert.equal(prompt, "Discard this recording?");
  assert.equal(attempts, 1);
  await peer.close();
  assert.equal((await read("live")).capture_id, recording.capture_id);
  page.off("request", watch);
  assert.equal(commands.length, 1);
  assert.equal(commands[0].headers()["x-rc-capture"], original.capture_id);
  assert.deepEqual(commands[0].postDataJSON(), {
    preview_id: original.preview_id,
  });
  console.log(
    "Preview reconnect, stale frames and intentional recording handoff passed.",
  );
}
