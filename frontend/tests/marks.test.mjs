import test from "node:test";
import assert from "node:assert/strict";
import { addMark, replaceMarks } from "../src/calibration/marks.ts";

const saved = {
  points: [
    [1, 2],
    [3, 2],
    [3, 4],
    [1, 4],
  ],
  finish: [
    [5, 6],
    [7, 8],
  ],
  reference: 12,
  finish_reference: 27,
  tile_points: [[1, 2, 0, 0]],
  use_grid: true,
};

test("a new rectangle restarts on the current frame without changing the finish", () => {
  const { value } = addMark(saved, "scale", 30, [9, 10]);
  assert.deepEqual(value.points, [[9, 10]]);
  assert.equal(value.reference, 30);
  assert.equal(value.use_grid, false);
  assert.equal(value.tile_points, null);
  assert.equal(value.finish, saved.finish);
  assert.equal(value.finish_reference, 27);
  assert.deepEqual(addMark(value, "scale", 31, [4, 8]), { seek: 30 });
  assert.equal(addMark(value, "scale", 30, [4, 8]).value.points.length, 2);
  assert.equal(saved.points.length, 4);
});

test("line placement, undo and clear keep the scale and fitted tile points", () => {
  const { value } = addMark(saved, "finish", 40, [5, 3]);
  assert.deepEqual(value, { ...saved, finish: [[5, 3]], finish_reference: 40 });
  assert.deepEqual(addMark(value, "finish", 12, [2, 3]), { seek: 40 });
  const line = addMark(value, "finish", 40, [2, 3]).value;
  assert.deepEqual(
    replaceMarks(line, "finish", line.finish.slice(0, -1)),
    value,
  );
  assert.deepEqual(replaceMarks(line, "finish", []), { ...value, finish: [] });
  assert.equal(replaceMarks(saved, "scale", []).tile_points, null);
});

test("legacy marks with no reference return to frame zero", () => {
  const cal = { ...saved, reference: undefined, points: [[1, 2]] };
  assert.deepEqual(addMark(cal, "scale", 5, [3, 4]), { seek: 0 });
  assert.equal(addMark(cal, "scale", 0, [3, 4]).value.reference, 0);
});
