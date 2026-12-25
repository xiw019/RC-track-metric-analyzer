import { gapScanNotice, limitsCutTrack, limitsOutdated, trackingNotice } from "../src/analysis/outcome.ts";
import test from "node:test";
import assert from "node:assert/strict";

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

const lap = (marks) => ({ samples: marks.map((y) =>
  y === null ? { observed: false, world: null } : { observed: true, world: [2, y] }) });

test("A gap scan reports measured frames gained across all cars", () => {
  const before = { cars: [lap([1, null, null, 1]), lap([1, null, 1])] };
  assert.equal(gapScanNotice(before, { cars: [lap([1, 1, null, 1]), lap([1, 1, 1])] }),
    "Gap scan finished. Recovered 2 of 3 missed frames.");
  assert.equal(gapScanNotice(before, before), "Gap scan finished. Recovered 0 of 3 missed frames.");
});

test("Repeated losses at the outline mean that it cuts through the track", () => {
  const outer = [[0, 0], [4, 0], [4, 3], [0, 3]];
  const result = (...cars) => ({ limits_applied: true, calibration: { drive_mask: { outer, holes: [] } }, cars });
  const cut = lap([1, 0.05, null, null, 1, 0.05, null, 1]);
  assert.equal(limitsCutTrack(result(cut)), true);
  assert.equal(limitsCutTrack(result(lap([1, 0.05, null, 1]))), false, "one crash");
  assert.equal(limitsCutTrack(result(lap([1.5, null, 1.5, null, 1.5]))), false, "lost inside");
  assert.equal(limitsCutTrack(result(lap([0.05, 1, 0.05, 1]))), false, "never lost");
  assert.equal(limitsCutTrack({ ...result(cut), limits_applied: false }), false);
  // Extending the outline over the lane settles the notice before the next analysis.
  const wider = { drive_mask: { outer: [[0, -1.4], [4, -1.4], [4, 3], [0, 3]], holes: [] } };
  assert.equal(limitsCutTrack({ ...result(cut), calibration: wider }), false);
  assert.equal(limitsCutTrack({ ...result(cut), calibration: null }), false);
});

test("Results predate the limits until tracking runs with the current outline", () => {
  const mask = (y) => ({ outer: [[0, y], [4, y], [4, 3]], holes: [] });
  const outdated = (limits, now) => limitsOutdated({ limits, calibration: now && { drive_mask: now } });
  assert.equal(outdated(mask(0), mask(0)), false);
  assert.equal(outdated(mask(0), mask(-1)), true);
  assert.equal(outdated(null, mask(0)), true, "limits added after tracking");
  assert.equal(outdated(mask(0), null), true, "limits cleared after tracking");
  assert.equal(outdated(null, { outer: [], holes: [] }), false);
  assert.equal(outdated(undefined, mask(0)), false, "a report of an older version");
});
