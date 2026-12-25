import { trackingNotice } from "../src/analysis/outcome.ts";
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
