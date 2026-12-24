export async function checkPreviewRelease(page, origin) {
  const button = (name) => page.getByRole("button", { name, exact: true });
  const run = page.locator(".actRun .actOpen").first();
  await page.goto(origin);
  for (const pending of [false, true]) {
    await run.click();
    await button("All tools").waitFor();
    // Keep the second request outstanding until the editor detaches its video.
    const preview = "**/api/videos/*/preview";
    if (pending) await page.route(preview, () => {}, { times: 1 });
    const request = pending && page.waitForRequest(preview);
    await button("All tools").click();
    await request;
    const video = await page.locator(".race-player video").elementHandle();
    if (!pending) await page.waitForFunction((v) => v.readyState > 1, video);
    await button("Back to runs").click();
    await run.waitFor();
    await page.waitForFunction((v) => !v.isConnected && !v.hasAttribute("src") &&
      v.paused && v.networkState === HTMLMediaElement.NETWORK_EMPTY, video);
    await video.dispose();
  }
}
