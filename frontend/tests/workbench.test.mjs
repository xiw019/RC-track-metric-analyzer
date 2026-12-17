import test from "node:test";
import assert from "node:assert/strict";
import { recordingSession } from "../src/analysis/workbench/session.ts";
import {
  speedColor,
  speedFraction,
  trends,
} from "../src/replay/speedColors.ts";

const v = {
  id: "test",
  name: "Practice",
  width: 1080,
  frames: 240,
  duration: 8,
  fps: 30,
};
const trace = {
  time: Array.from({ length: 201 }, (_, i) => i / 100),
  speed: Array(201).fill(12),
  sectors: [0.7, 0.7, 0.6],
};
const car = {
  id: 7,
  name: "White",
  laps: [1, 2].map((n) => ({
    lap_number: n,
    start_frame: 60 * n,
    end_frame: 60 * n + 60,
    lap_time: 2,
  })),
  samples: [
    {
      frame: 60,
      observed: true,
      x: 0,
      y: 5,
      world: [0, 3],
      phase: "decel",
      accel: -1,
      speed: 12,
    },
    { frame: 61, observed: false, x: 0, y: 0, world: [0, 0], speed: 0 },
  ],
  stats: { top_speed: 23, observed_fraction: 0.93 },
};
const result = {
  start_frame: 55,
  end_frame: 220,
  cars: [car],
  bird: { image: "/test.jpg", gridOrigin: [0, 0], ppm: 25, finish: [] },
  chrono: {
    length: 15,
    path: Array(201).fill([0, 0]),
    cars: { 7: { laps: { 1: trace, 2: trace } } },
  },
};
test("Reports preserve absolute video frames and leave tracking gaps empty", () => {
  const d = recordingSession(v, result);
  assert.equal(d.basic, false);
  assert.equal(d.first, 55);
  assert.equal(d.last, 220);
  assert.deepEqual(
    d.cars[0].laps.map((l) => [l.start, l.end]),
    [
      [2, 4],
      [4, 6],
    ],
  );
  assert.equal(d.cars[0].samples.length, v.frames);
  assert.equal(d.cars[0].samples[0], null);
  assert.equal(d.cars[0].samples[61], null);
  assert.equal(d.cars[0].samples[60][0], 0);
  assert.equal(d.cars[0].samples[60][8], speedColor(speedFraction(12, 24)));
  assert.equal(d.cars[0].samples[60][9], trends.decel.color);
});
test("Incomplete distance data keeps every car and timed lap on the timeline", () => {
  for (const change of [
    { bird: null },
    { chrono: null },
    { cars: [] },
    { cars: [{ ...car, laps: [car.laps[0]] }] },
  ]) {
    const input = { ...result, ...change };
    const data = recordingSession(v, input);
    assert.equal(data.basic, true);
    assert.deepEqual(
      data.cars.map((c) => c.laps.map((l) => l.n)),
      input.cars.map((c) => c.laps.map((l) => l.lap_number)),
    );
  }
  // One broken lap keeps its time and only leaves the comparison.
  const bad = structuredClone(result);
  bad.chrono.cars["7"].laps["1"] = { ...trace, time: [] };
  const partial = recordingSession(v, bad);
  assert.equal(partial.basic, false);
  assert.deepEqual(
    partial.cars[0].laps.map((l) => [l.total, l.traced, !!l.sec]),
    [
      [2, false, false],
      [2, true, true],
    ],
  );
});
test("Two cars with one lap each remain comparable by their recorded IDs", () => {
  const second = { ...car, id: 3, name: "Red", laps: car.laps.slice(1) };
  const d = recordingSession(v, {
    ...result,
    cars: [{ ...car, laps: car.laps.slice(0, 1) }, second],
    chrono: {
      ...result.chrono,
      cars: { ...result.chrono.cars, 3: { laps: { 2: trace } } },
    },
  });
  assert.equal(d.basic, false);
  assert.deepEqual(
    d.cars.map((c) => c.laps[0].n),
    [1, 2],
  );
});

test("Untracked recordings open at the source frame without synthetic results", () => {
  const d = recordingSession(v, null);
  assert.deepEqual(
    [d.basic, d.hasSpeed, d.hasCalibration, d.hasFinish],
    [true, false, false, false],
  );
  assert.deepEqual([d.first, d.last, d.cars], [0, 239, []]);
});
test("A missing trace in a mixed field never hides another car or its laps", () => {
  const d = recordingSession(v, {
    ...result,
    cars: [car, { ...car, id: 11, laps: [], name: "Second" }],
  });
  assert.equal(d.basic, false);
  assert.equal(d.hasSpeed, true);
  assert.deepEqual(
    d.cars.map((c) => c.laps.length),
    [2, 0],
  );
});
test("A corrupt trace cannot enter distance comparison", () => {
  const bad = structuredClone(result);
  bad.chrono.cars[7].laps[2].speed[10] = null;
  const corrupt = recordingSession(v, bad).cars[0].laps[1];
  assert.deepEqual([corrupt.traced, corrupt.speed], [false, undefined]);
  // Without a racing line no lap can be compared, but the report stays open.
  const lost = recordingSession(v, {
    ...result,
    chrono: { ...result.chrono, path: undefined },
  });
  assert.deepEqual(
    [lost.basic, lost.path, lost.length],
    [false, undefined, undefined],
  );
  assert.ok(lost.cars[0].laps.every((l) => !l.traced));
  delete bad.chrono.cars;
  assert.equal(recordingSession(v, bad).cars[0].laps.length, 2);
});
