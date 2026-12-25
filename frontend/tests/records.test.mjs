import assert from "node:assert/strict";
import test from "node:test";
import { fastest, lapTable } from "../src/replay/records.ts";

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
test("Fastest keeps the first tied lap object and marks only that row in the CSV", () => {
  const zero = { ...next, lap_number: 0 };
  const tied = { ...next, estimated: false };
  const entry = { ...car, laps: Object.freeze([first, zero, tied]) };
  assert.equal(fastest(entry), zero);
  assert.equal(fastest({ ...car, laps: [] }), undefined);
  const flags = lapTable([entry], 10).trim().split("\r\n").slice(1)
    .map((line) => line.split(",").slice(8, 10));
  assert.deepEqual(flags, [["0", "0"], ["1", "1"], ["0", "0"]]);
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

test("A span without a lap time keeps its bounds in the CSV and is never the best", () => {
  const entry = { ...car, laps: [first, { ...next, lap_time: null }] };
  assert.equal(fastest(entry), first);
  const cells = lapTable([entry], 10).trim().split("\r\n").at(-1).split(",");
  assert.deepEqual([cells[7], cells[8]], ["", "0"]);
});
