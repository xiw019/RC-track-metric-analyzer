import { gapScanNotice, trackingNotice } from "../src/analysis/outcome.ts";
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
