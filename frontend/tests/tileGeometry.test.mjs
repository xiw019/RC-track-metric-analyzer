import { checkRows } from "../src/calibration/tileGeometry.ts";
import test from "node:test";
import assert from "node:assert/strict";

test("The tile editor distinguishes duplicate corners and insufficient coverage", () => {
  const video = { width: 640, height: 480 };
  const marks = Array.from({ length: 16 }, (_, i) => [
    100 * (i % 4),
    80 * Math.floor(i / 4),
    String(i % 4),
    String(Math.floor(i / 4)),
  ]);
  const original = structuredClone(marks);
  const { ties, error } = checkRows(marks, video);
  assert.deepEqual(marks, original);
  assert.equal(error, "");
  assert.deepEqual(ties[15], [300, 240, 3, 3]);
  assert.match(checkRows([...marks, marks[0]], video).error, /share/);
  assert.match(checkRows(marks.slice(0, 11), video).error, /more/);
  assert.match(
    checkRows(
      marks.map(([x, y, i, j]) => [x / 10, y / 10, i, j]),
      video,
    ).error,
    /2%/,
  );
});
