import assert from "node:assert/strict";
import test from "node:test";
import {
  lapAt,
  lapElapsed,
  crossingElapsed,
  fastest,
  lapTable,
  carPathTable,
} from "../src/replay/records.ts";

const first = {
  lap_number: 1,
  start_frame: 41,
  end_frame: 44,
  start_time: 4.08,
  end_time: 4.39,
  lap_time: 0.31,
  missing_frames: 1,
};
const next = {
  lap_number: 2,
  start_frame: 44,
  end_frame: 46,
  start_time: 4.39,
  end_time: 4.58,
  lap_time: 0.19,
  estimated: true,
};
const car = {
  id: 6,
  name: "Red",
  laps: [first, next],
  samples: Array.from({ length: 8 }, (_, i) => ({
    frame: 40 + i,
    x: 120,
    y: 18,
    observed: i !== 2,
    state: i === 2 ? "predicted" : "tracked",
    world: null,
  })),
};
test("Each clock honors its own lap boundaries and a selected finish", () => {
  assert.equal(lapAt(car, 40), undefined);
  assert.equal(lapAt(car, 44), next);
  assert.equal(lapAt(car, 44, first), first);
  assert.equal(lapAt(car, 46), next);
  assert.equal(lapAt(car, 47), undefined);
  assert.equal(lapElapsed(first, 44, 10), 0.31);
  assert.equal(lapElapsed(next, 44, 10), 0);
  assert.equal(crossingElapsed(first, 44, 10), first.lap_time);
  assert.ok(Math.abs(crossingElapsed(next, 44, 10) - 0.01) < 1e-9);
  assert.ok(Math.abs(lapElapsed(next, 45, 10) - 0.11) < 1e-9);
  assert.equal(fastest(car), next);
});
test("Fastest keeps the first tied lap object and marks only that row in the CSV", () => {
  const zero = { ...next, lap_number: 0 };
  const tied = { ...next, estimated: false };
  const entry = { ...car, laps: Object.freeze([first, zero, tied]) };
  assert.equal(fastest(entry), zero);
  assert.equal(fastest({ ...car, laps: [] }), undefined);
  const flags = lapTable([entry], 10).trim().split("\r\n").slice(1)
    .map((line) => line.split(",").slice(8, 10));
  assert.deepEqual(flags, [["0", "0"], ["1", "1"], ["0", "0"]]);
  assert.equal(fastest(entry, 0), tied);
  assert.equal(fastest({ ...car, laps: [zero] }, 0), undefined);
});
test("Trajectory exports retain original frames, blank missed samples and include the selected finish", () => {
  const rows = carPathTable(car, 10)
    .trim()
    .split("\r\n")
    .slice(1)
    .map((s) => s.split(","));
  assert.equal(rows.length, 8);
  assert.deepEqual(
    rows.map((r) => r[4]),
    ["", "1", "1", "1", "2", "2", "", ""],
  );
  assert.deepEqual(rows[2].slice(11), ["", "", "", "", ""]);
  const lap = carPathTable(car, 10, first)
    .trim()
    .split("\r\n")
    .slice(1)
    .map((s) => s.split(","));
  assert.equal(lap.length, 4);
  assert.deepEqual(lap.at(-1).slice(2, 7), ["44", "4.4", "1", "0.31", "0.31"]);
});
test("Lap tables separate personal bests, mark estimates and quote spreadsheet names", () => {
  const second = { ...car, id: 3, name: '=7,"test"', laps: [first] };
  const lines = lapTable([car, second], 10).trim().split("\r\n");
  assert.equal(lines.length, 4);
  assert.ok(lines[1].endsWith(",0,0,1"));
  assert.ok(lines[2].endsWith(",1,1,"));
  assert.ok(lines[3].startsWith('3,"\'=7,""test""",'));
  assert.ok(lines[3].endsWith(",1,0,1"));
});
