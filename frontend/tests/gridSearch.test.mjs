import test from "node:test";
import assert from "node:assert/strict";
import {
  gridProposal,
  initialGridSearch,
} from "../src/calibration/gridSearch.ts";

const video = { id: "practice", calibration: null };
const blank = { points: [], finish: [], width: 0.5, height: 0.5 };
const finish = [
  [36, 70],
  [90, 86],
];
const corners = [
  [10, 10],
  [85, 10],
  [85, 50],
  [10, 50],
];
const found = {
  reference: 120,
  width: 3,
  height: 2,
  points: corners,
  tile_points: [
    [10, 10, 0, 0],
    [85, 10, 6, 0],
  ],
  inspection: { lines: [] },
};

test("A new recording starts a grid search on the first selected frame", () => {
  for (const cal of [blank, { ...blank, finish, finish_reference: 42 }]) {
    assert.deepEqual(initialGridSearch(video, cal, true, 120), {
      kind: "searching",
      frame: 120,
    });
  }
});

test("Saved scales, preset grids and manual work take priority on return", () => {
  const saved = { ...blank, points: corners };
  const examples = [
    [{ ...video, calibration: saved }, saved, true],
    [{ ...video, grid: [9, 6] }, blank, true],
    [video, blank, false],
    [video, { ...blank, points: corners.slice(0, 1) }, true],
    [video, { ...blank, reference: 0 }, true],
    [video, { ...blank, tile_points: found.tile_points }, true],
    [video, { ...blank, height: 4 }, true],
    [video, { ...blank, width: 3 }, true],
    [video, { ...blank, finish: finish.slice(0, 1) }, true],
  ];
  for (const [recording, cal, tiles] of examples) {
    assert.equal(initialGridSearch(recording, cal, tiles, 0).kind, "manual");
  }
});

test("Review uses the latest finish line and leaves manual points untouched", () => {
  const draft = { ...blank, finish, finish_reference: 32, points: [[20, 10]] };
  const before = structuredClone(draft);
  const { inspection, ...scale } = found;
  assert.deepEqual(gridProposal(draft, found), {
    ...draft,
    ...scale,
    use_grid: false,
  });
  assert.deepEqual(draft, before);
});
