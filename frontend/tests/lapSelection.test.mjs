import { replayHistory } from "../src/analysis/workbench/history.ts";
import { brakingPairs } from "../src/analysis/metrics.ts";
import test from "node:test";
import assert from "node:assert/strict";
import {
  fastest,
  rankLaps,
  promote,
  toggle,
} from "../src/analysis/workbench/selection.ts";

const a = { car: 0, lap: 0 },
  b = { car: 1, lap: 0 },
  c = { car: 0, lap: 1 };
test("Focus and reference swaps preserve every overlay and the original list", () => {
  const laps = [a, b, c];
  assert.deepEqual(promote(laps, c, 0), [c, b, a]);
  assert.deepEqual(promote(laps, a, 1), [b, a, c]);
  assert.deepEqual(promote(laps, c, 1), [a, c, b]);
  assert.deepEqual(laps, [a, b, c]);
});
test("Selection uses both car and lap and can return to one or no laps", () => {
  const laps = toggle([a], b);
  assert.deepEqual(toggle(laps, { ...a }), [b]);
  assert.deepEqual(toggle([b], b), []);
  assert.deepEqual(promote([a], c, 0), [c, a]);
  assert.deepEqual(promote([a], a, 1), [a]);
});
test("Quick comparison ranks whole laps without reordering the source", () => {
  const car = { laps: [9, 7, 12, 8].map((total) => ({ total, aligned: true })) };
  assert.deepEqual(fastest(rankLaps([car])), [{ car: 0, lap: 3 }, c, a]);
  assert.deepEqual(fastest(rankLaps([car, { laps: [{ total: 8, aligned: true }] }])), [b, c]);
  // The fastest lap has no distance data here.
  assert.deepEqual(fastest(rankLaps([{ laps: [{ total: 6, aligned: false }, { total: 7, aligned: true }] }])), [c]);
  assert.equal(car.laps[0].total, 9);
});

test("Multi-car comparison reuses the report order and keeps the first tied lap", () => {
  let reads = 0;
  const laps = Array.from({ length: 500 }, (_, i) => ({
    aligned: true,
    get total() { reads++; return i === 37 || i === 72 ? 7 : 9; },
  }));
  const ranked = rankLaps([{ laps }, { laps: [] }, { laps }]);
  reads = 0;
  for (let i = 0; i < 10; i++)
    assert.deepEqual(fastest(ranked), [{ car: 2, lap: 37 }, { car: 0, lap: 37 }]);
  assert.equal(reads, 0);
  const sorted = ranked.byTime();
  assert.equal(sorted[0].j, 37);
  assert.equal(ranked.rows[0].j, 0);
  reads = 0;
  assert.equal(ranked.byTime(), sorted);
  assert.equal(reads, 0);
  assert.deepEqual(fastest(rankLaps([])), []);
});

test("Bookmarks stay with one source and expire when its timing changes", () => {
  const open = replayHistory();
  const run = {
    key: "first",
    first: 0,
    last: 27,
    cars: [{ laps: [{ n: 1, start: 0, end: 2 }] }],
  };
  const selection = [{ ...a }];
  open(run, "session/run/first").remember({ selection, position: 50, frame: 11 });
  assert.equal(open(run, "session/other/first").bookmark, undefined);
  assert.equal(open(run, "session/run/first").bookmark.frame, 11);
  open(run).remember({ selection, position: 75, frame: 14 });
  selection[0].car = 2;
  assert.equal(open({ ...run, key: "other" }).bookmark, undefined);
  assert.deepEqual(open(run).bookmark, {
    selection: [a],
    position: 75,
    frame: 14,
  });
  assert.equal(open({ ...run, last: 26 }).bookmark, undefined);
  assert.equal(open(run).bookmark, undefined);
  const withIds = { ...run, cars: [5, 9].map((id) => ({ ...run.cars[0], id })) };
  open(withIds).remember({ selection: [a], position: 50, frame: 11 });
  assert.equal(open({ ...withIds, cars: [...withIds.cars].reverse() }).bookmark, undefined);
  open(withIds).remember({ selection: [a], position: 50, frame: 11 });
  assert.equal(open({ ...withIds, revision: "another" }).bookmark, undefined);
});

test("Braking zones pair by the track that they share, and each has one partner", () => {
  const zone = (start, end) => ({ start, end });
  const focus = [zone(2, 4), zone(4.5, 6), zone(9, 10)];
  const reference = [zone(3, 5.5), zone(8, 8.9)];
  assert.deepEqual(brakingPairs(focus, reference).map((pair) => pair.reference), [reference[0], undefined, undefined]);
});
