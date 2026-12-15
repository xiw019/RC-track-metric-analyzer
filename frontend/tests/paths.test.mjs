import assert from "node:assert/strict";
import test from "node:test";
import { bySamples, frameRange, sessionTrace } from "../src/replay/paths.ts";

const point = (frame) => ({ frame, x: frame, y: 7, observed: true });

test("Range selection preserves inclusive bounds and sparse frame numbers", () => {
  const rows = [10, 11, 14, 17, 18, 32].map(point);
  for (let first = 8; first <= 34; first++) {
    for (let last = first - 1; last <= 34; last++) {
      assert.deepEqual(
        frameRange(rows, first, last),
        rows.filter((s) => s.frame >= first && s.frame <= last),
      );
    }
  }
  assert.equal(frameRange(rows, 10, 32), rows);
  assert.equal(frameRange(rows, 0, 40), rows);
  assert.deepEqual(frameRange([], 0, 0), []);
});

test("Switching cars reuses geometry until the analysis changes", () => {
  const green = [point(5), point(6)];
  const red = [point(5), point(7)];
  const path = sessionTrace(green);
  assert.notEqual(path, sessionTrace(red));
  assert.equal(path, sessionTrace(green));
  const corrected = [point(5), { ...point(6), x: 90 }];
  assert.equal(sessionTrace(corrected).d, "M5.0 7.0 L90.0 7.0");
  assert.equal(path.d, "M5.0 7.0 L6.0 7.0");
});

test("Missing frames, corrections and recovery dots stay separate", () => {
  const rows = [
    point(1),
    { frame: 2, observed: false, recovery: { x: 12, y: 4 } },
    { frame: 3, observed: false },
    point(4),
    { ...point(5), state: "corrected" },
    point(6),
    point(10),
  ];
  assert.deepEqual(sessionTrace(rows), {
    d: "M1.0 7.0 M4.0 7.0 M5.0 7.0 L6.0 7.0 M10.0 7.0",
    dots: "M12.0 4.0l.01 0",
    holes: [{ start: 2, end: 3 }],
  });
});

test("Chart builders cache empty results and keep their settings independent", () => {
  let builds = 0;
  const empty = bySamples(() => {
    builds++;
    return null;
  });
  const other = bySamples(() => 32);
  const rows = [];
  assert.equal(empty(rows), null);
  assert.equal(other(rows), 32);
  assert.equal(empty(rows), null);
  assert.equal(builds, 1);
});
