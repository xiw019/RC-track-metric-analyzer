import test from "node:test";
import assert from "node:assert/strict";
import {
  dragPosition,
  moveIssue,
  withMarks,
} from "../src/calibration/pointEdits.ts";

const video = { width: 1920, height: 1080 };
const marks = [
  [200, 50, 0, 0],
  [700, 60, 5, 0],
  [800, 500, 5, 4],
  [100, 480, 0, 4],
  [300, 150, 1, 1],
  [390, 255, 2, 2],
];

test("Drag distances are measured in video pixels at every zoom level", () => {
  const start = [120.25, 200.5];
  for (const zoom of [1, 2, 4]) {
    const size = { width: 960 * zoom, height: 540 * zoom };
    assert.deepEqual(
      dragPosition(start, 6 * zoom, -3 * zoom, size, video),
      [132.25, 194.5],
    );
    assert.deepEqual(dragPosition(start, 0, 0, size, video), start);
  }
});

test("A drag beyond the image stays inside the reference frame", () => {
  const start = [100, 200];
  assert.deepEqual(dragPosition(start, 5000, -3000, video, video), [1919, 0]);
  assert.deepEqual(dragPosition(start, -999, 6000, video, video), [0, 1079]);
});

test("Invalid moves cannot cross corners or cover a second mark", () => {
  assert.match(moveIssue(marks, 0, [775, 490]), /order/);
  assert.match(moveIssue(marks, 2, [200, 50]), /already/);
  assert.match(moveIssue(marks, 4, [390.5, 255]), /already/);
  assert.equal(moveIssue(marks, 1, [689.5, 65]), "");
  assert.equal(moveIssue(marks, 4, [301, 151]), "");
});

test("Updated corners match the tile list while the old scale and timing stay intact", () => {
  const saved = {
    width: 2.5,
    height: 2,
    reference: 256,
    finish_reference: 7,
    finish: [
      [72, 15],
      [98, 23],
    ],
    points: marks.slice(0, 4).map((p) => p.slice(0, 2)),
    tile_points: marks,
    use_grid: false,
  };
  const before = structuredClone(saved);
  const edited = structuredClone(marks);
  edited[2][0] = 802.5;
  edited[5][1] = 258;
  const updated = withMarks(saved, edited);
  assert.deepEqual(
    updated.points,
    edited.slice(0, 4).map((p) => p.slice(0, 2)),
  );
  assert.deepEqual(updated.tile_points[5], [390, 258, 2, 2]);
  assert.deepEqual(updated, {
    ...saved,
    points: updated.points,
    tile_points: edited,
  });
  assert.deepEqual(before, saved);
});
