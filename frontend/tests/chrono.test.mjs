import assert from "node:assert/strict";
import test from "node:test";
import {
  defaultComparison,
  floorToOverhead,
  gainColors,
  gapTrace,
  positionAt,
  GAIN,
  LOSS,
  sectorStart,
  signed,
  traceFrame,
  traceSeconds,
  valueAt,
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

test("comparison prefers another car even when slower and keeps input order on ties", () => {
  const shown = { car: 1, lap: 0 };
  const mine = { ...car(1, []), laps: [lap(0, 6), lap(7, 7), lap(2, 7)] };
  const rival = { ...car(9, []), laps: [{ ...lap(0, 8), estimated: true }, lap(1, 8)] };
  const cars = [mine, car(3, []), rival, car(2, [8])];
  const original = structuredClone(cars);
  assert.deepEqual(defaultComparison(cars), shown);
  assert.deepEqual(defaultComparison(cars, shown), { car: 9, lap: 0 });
  assert.deepEqual(defaultComparison(cars.slice(0, 2), shown), { car: 1, lap: 7 });
  assert.deepEqual(cars, original);
  assert.equal(defaultComparison([car(1, [6])], { car: 1, lap: 1 }), undefined);
  assert.equal(defaultComparison([car(1, [])]), undefined);
  assert.equal(defaultComparison([]), undefined);
});

test("the live gap compares the time at the same place on the track", () => {
  // Five points along the lap. The other lap is half a second quicker by the middle.
  const mine = { sectors: [3, 3, 4], time: [0, 2.5, 5, 7.5, 10], speed: [], brakes: [] };
  const theirs = { sectors: [3, 2.5, 4], time: [0, 2.25, 4.5, 7, 9.5], speed: [], brakes: [] };
  assert.deepEqual(gapTrace(mine, theirs), [0, 0.25, 0.5, 0.5, 0.5]);
  assert.deepEqual(gainColors(theirs, mine).slice(1, 3), [GAIN, GAIN]);
  assert.deepEqual(gainColors(mine, theirs).slice(1, 3), [LOSS, LOSS]);
});

test("sector jumps use the original frame range of the source lap", () => {
  const run = { ...lap(2, 10), start_frame: 960, end_frame: 1560 };
  const profile = { sectors: [2.217, 3.6, 4.183] };
  const jumps = profile.sectors.map((_, i) => traceFrame(run, sectorStart(profile, i)));
  assert.deepEqual(jumps, [960, 1093, 1309]);
  assert.equal(traceFrame(run, -0.01), 960);
  assert.equal(traceFrame(run, 10.003), 1560);
  assert.equal(traceSeconds(run, 959), undefined);
  assert.equal(traceSeconds(run, 1561), undefined);
  for (let f = 960; f <= 1560; f++) {
    assert.equal(traceFrame(run, traceSeconds(run, f)), f);
  }
});

test("chart and live gap compare the same distance even with uneven pacing", () => {
  const mine = { time: [0, 1, 3, 7, 10] };
  const theirs = { time: [0, 2, 4, 8, 9] };
  const i = positionAt(mine, 2);
  assert.equal(i, 1.5);
  assert.equal(valueAt([0, 10, 20, 30, 40], i), 15);
  assert.equal(valueAt([10, 14, 20, 18, 12], i), 17);
  assert.equal(2 - valueAt(theirs.time, i), -1);
  assert.equal(gapTrace(mine, theirs).at(-1), 1);
  assert.equal(positionAt(mine, 10.001), 4);
  assert.equal(positionAt(mine, 0), 0);
  assert.equal(positionAt({ time: [0, 1, 1, 2] }, 1), 2);
});

test("floor positions use the calibrated crop even without tracked samples", () => {
  // A manual grid anchored at (1, 2) metres, with a crop starting at (-1, -0.5).
  const view = { maskOrigin: [-1, -0.5], gridOrigin: [180, 225], ppm: 90 };
  const project = floorToOverhead(view);
  assert.deepEqual(project([1, 2]), view.gridOrigin);
  assert.deepEqual(project([0, 0]), [90, 45]);
  assert.deepEqual(project([2.5, 1.5]), [315, 180]);
  assert.deepEqual(floorToOverhead({ gridOrigin: [90, 45], ppm: 90 })([2.5, 1.5]), [315, 180]);
});

test("gaps are signed", () => {
  assert.equal(signed(0.1234), "+0.123");
  assert.equal(signed(-0.5), "−0.500");
});
