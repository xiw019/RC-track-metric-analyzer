import assert from "node:assert/strict";
import test from "node:test";
import {
  cleanLaps,
  defaultComparison,
  floorToOverhead,
  gainColors,
  gapAt,
  GAIN,
  LOSS,
  sectorDeltas,
  signed,
} from "../src/replay/chrono.ts";

const lap = (n, t) => ({ lap_number: n, start_frame: 0, end_frame: 1, lap_time: t });
const car = (id, times) => ({ id, name: "Car " + id, samples: [], laps: times.map((t, i) => lap(i + 1, t)) });

test("the default comparison is the fastest lap by another car", () => {
  const cars = [car(1, [10.2, 9.9]), car(2, [9.8, 10.5]), car(3, [9.7])];
  assert.deepEqual(defaultComparison(cars, { car: 3, lap: 1 }), { car: 2, lap: 1 });
  assert.deepEqual(defaultComparison(cars, { car: 1, lap: 2 }), { car: 3, lap: 1 });
  // With one car, compare with its own next lap.
  assert.deepEqual(defaultComparison([car(1, [10, 9])], { car: 1, lap: 2 }), { car: 1, lap: 1 });
});

test("the live gap compares the time at the same place on the track", () => {
  // Five points along the lap. The other lap is half a second quicker by the middle.
  const mine = { sectors: [3, 3, 4], time: [0, 2.5, 5, 7.5, 10], speed: [], brakes: [] };
  const theirs = { sectors: [3, 2.5, 4], time: [0, 2.25, 4.5, 7, 9.5], speed: [], brakes: [] };
  assert.equal(gapAt(mine, theirs, 5), 0.5);
  assert.equal(gapAt(mine, theirs, 0), 0);
  assert.deepEqual(sectorDeltas(mine, theirs), [0, 0.5, 0]);
  assert.deepEqual(gainColors(theirs, mine).slice(1, 3), [GAIN, GAIN]);
  assert.deepEqual(gainColors(mine, theirs).slice(1, 3), [LOSS, LOSS]);
});

test("slow laps are left out as mistakes", () => {
  assert.deepEqual(cleanLaps([10, 10.2, 11, 9.9]), [true, true, false, true]);
});

test("floor positions map onto the overhead picture", () => {
  const samples = [
    [0, 0],
    [1, 0],
    [0, 1],
    [2, 3],
  ].map(([x, y]) => ({ observed: true, world: [x, y], bev: [100 + 50 * x, 400 - 50 * y] }));
  const map = floorToOverhead([{ ...car(1, []), samples }]);
  const [u, v] = map([4, 2]);
  assert.ok(Math.abs(u - 300) < 1e-6 && Math.abs(v - 300) < 1e-6);
  assert.equal(floorToOverhead([car(1, [])]), undefined);
});

test("gaps are signed", () => {
  assert.equal(signed(0.1234), "+0.123");
  assert.equal(signed(-0.5), "−0.500");
});
