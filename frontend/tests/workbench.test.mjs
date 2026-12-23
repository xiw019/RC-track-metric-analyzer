import test from "node:test";
import assert from "node:assert/strict";
import { frameIndex, recordingSession } from "../src/analysis/workbench/session.ts";
import {
  measuredSpeedColor,
  speedColor,
  speedFraction,
  trendFor,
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
  const sample = d.cars[0].samples[60];
  assert.equal(sample, car.samples[0]);
  assert.equal(sample.x, 0);
  assert.equal(
    measuredSpeedColor(sample.speed, d.ceiling),
    speedColor(speedFraction(12, 24)),
  );
  assert.equal(trendFor(sample).color, trends.decel.color);
});
test("Reopening a report reuses measurements and reads the current calibration", () => {
  const index = frameIndex(v.frames);
  const original = recordingSession(v, result, index);
  const outer = [
    [0, 0],
    [10, 0],
    [10, 10],
  ];
  const calibration = {
    points: outer,
    finish: outer.slice(0, 2),
    drive_mask: { outer },
  };
  const reopened = recordingSession({ ...v, calibration }, result, index);
  assert.equal(reopened.cars[0].samples, original.cars[0].samples);
  assert.equal(original.limits, undefined);
  assert.deepEqual(reopened.limits, outer);
  assert.equal(reopened.hasCalibration, true);
  assert.equal(reopened.hasFinish, true);
});
test("A corrected report replaces measurements and rescales the shared field", () => {
  const index = frameIndex(v.frames);
  const original = recordingSession(v, result, index);
  const updated = { ...car.samples[0], x: 9, speed: 42 };
  const corrected = recordingSession(v, {
    ...result,
    cars: [
      {
        ...car,
        name: "Blue",
        samples: [updated],
        laps: car.laps.slice(1),
        stats: { top_speed: 42 },
      },
      { ...car, id: 8 },
    ],
  }, index);
  const [blue, white] = corrected.cars;
  assert.equal(blue.name, "Blue");
  assert.equal(blue.samples[60], updated);
  assert.deepEqual(
    blue.laps.map((lap) => lap.n),
    [2],
  );
  assert.equal(white.samples, original.cars[0].samples);
  assert.equal(original.ceiling, 24);
  assert.equal(corrected.ceiling, 42);
  assert.equal(
    measuredSpeedColor(white.samples[60].speed, corrected.ceiling),
    speedColor(speedFraction(12, 42)),
  );
});
test("A second linked view uses its own frame count and replay clock", () => {
  const first = recordingSession(v, result);
  const second = recordingSession(
    { ...v, id: "other", frames: 360, fps: 60 },
    result,
  );
  assert.equal(second.key, "other");
  assert.equal(second.cars[0].samples.length, 360);
  assert.equal(second.cars[0].laps[0].start, 1);
  assert.equal(first.cars[0].samples.length, 240);
  assert.equal(first.cars[0].laps[0].start, 2);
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
  const bad = structuredClone(result);
  bad.chrono.cars["7"].laps["1"].time = [];
  assert.equal(recordingSession(v, bad).basic, true);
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
  assert.equal(d.basic, true);
  assert.equal(d.hasSpeed, true);
  assert.deepEqual(
    d.cars.map((c) => c.laps.length),
    [2, 0],
  );
});
test("A corrupt trace cannot enter distance comparison", () => {
  const bad = structuredClone(result);
  bad.chrono.cars[7].laps[2].speed[10] = null;
  assert.equal(recordingSession(v, bad).basic, true);
  delete bad.chrono.cars;
  assert.equal(recordingSession(v, bad).cars[0].laps.length, 2);
});
