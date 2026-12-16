import test from "node:test";
import assert from "node:assert/strict";
import {
  floorLine,
  lineLength,
  mapPoint,
  nearbyPass,
} from "../src/calibration/finishLine.ts";

test("A wide pass just beyond either end warns only for a matching observed crossing", () => {
  const gate = [[0, 0], [100, 0]];
  const car = { name: "Pink", samples: [
    { frame: 0, bev: [50, -5], observed: true },
    { frame: 1, bev: [50, 5], observed: true },
    { frame: 8, bev: [110, -5], observed: true },
    { frame: 9, bev: [114, 5], observed: true },
  ] };
  assert.deepEqual(nearbyPass([car], gate, 100), { name: "Pink", end: "B" });
  assert.deepEqual(nearbyPass([car], [...gate].reverse(), 100), { name: "Pink", end: "A" });
  assert.equal(nearbyPass([car], [[0, 0], [125, 0]], 100), undefined);
  assert.equal(nearbyPass([car], [[0, 0], [70, 0]], 100), undefined);
  assert.equal(nearbyPass([car], [], 100), undefined);
  car.samples[3].observed = false;
  assert.equal(nearbyPass([car], gate, 100), undefined);
  car.samples[3].observed = true;
  car.samples[3].frame = 10;
  assert.equal(nearbyPass([car], gate, 100), undefined);
  car.samples[3].frame = 9;
  car.samples[3].bev[1] = -8;
  car.samples[2].bev[1] = 8;
  assert.equal(nearbyPass([car], gate, 100), undefined);
});

const map = {
  width: 1200,
  height: 600,
  maskOrigin: [-2, 1],
  ppm: 100,
  planeKey: "practice",
};

test("Zoom and scroll preserve the point on the overhead map", () => {
  const single = { width: 600, height: 300, left: 60, top: 40 };
  const zoomed = { width: 2400, height: 1200, left: -840, top: -260 };
  assert.deepEqual(mapPoint(map, single, 360, 140), [600, 200]);
  assert.deepEqual(mapPoint(map, zoomed, 360, 140), [600, 200]);
  assert.deepEqual(mapPoint(map, single, 800, -10), [1199, 0]);
});

test("The same finish line maps to identical metres after a different crop", () => {
  const gate = [
    [300, 150],
    [300, 250],
  ];
  const other = { ...map, maskOrigin: [0, 0], ppm: 80 };
  const expected = {
    plane_key: "practice",
    finish: [
      [1, 2.5],
      [1, 3.5],
    ],
  };
  assert.deepEqual(floorLine(map, gate), expected);
  assert.deepEqual(
    floorLine(other, [
      [80, 200],
      [80, 280],
    ]),
    expected,
  );
  assert.equal(lineLength(gate) / map.ppm, 1);
});

test("Clearing sends an empty line and stale maps need a refresh", () => {
  assert.deepEqual(floorLine(map, []).finish, []);
  assert.equal(lineLength([[3, 2]]), 0);
  for (const invalid of [
    { planeKey: "" },
    { maskOrigin: undefined },
    { ppm: 0 },
  ])
    assert.throws(() => floorLine({ ...map, ...invalid }, []), /Reopen/);
});
