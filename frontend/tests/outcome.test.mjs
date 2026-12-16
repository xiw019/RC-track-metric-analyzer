import { reviewFrame, trackingNotice } from "../src/analysis/outcome.ts";
import test from "node:test";
import assert from "node:assert/strict";

test("The first stable observed run supplies the review frame", () => {
  const samples = Array.from({ length: 20 }, (_, i) => ({
    frame: i + 50,
    observed: i !== 2,
    g_total: 1,
  }));
  const video = { cars: [{ samples }], start_frame: 50 };
  assert.equal(reviewFrame(video, 12), 61);
  samples[11].g_total = null;
  assert.equal(reviewFrame(video, 12), 50);
  assert.equal(reviewFrame({ start_frame: 7, cars: [] }, 30), 7);
});
test("The completion message omits missing diagnostics and preserves reported counts", () => {
  assert.equal(trackingNotice({}), "Tracking complete.");
  assert.equal(
    trackingNotice({
      association: { reid: { reidentified: 0 } },
      bidirectional: { accepted: 4 },
    }),
    "Tracking complete.  /  ReID matches · 0  /  Bidirectional · 4 recovered",
  );
});
