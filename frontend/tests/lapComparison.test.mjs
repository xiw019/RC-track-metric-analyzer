import assert from "node:assert/strict";
import test from "node:test";
import {
  align,
  channelData,
  comparisonPair,
  closestIndex,
  mapProjection,
  worldLine,
} from "../src/replay/lapComparison.ts";

function fixture() {
  const a = { lap_number: 1, start_frame: 400, end_frame: 404, lap_time: 4.00003 };
  const b = { lap_number: 1, start_frame: 1300, end_frame: 1304, lap_time: 5 };
  const cars = [
    { id: 7, laps: [a], samples: [] },
    { id: 9, laps: [b], samples: [] },
  ];
  const profile = (secs) => ({
    time: [0, secs / 4, secs / 2, secs],
    speed: [16.09344, 18, 22, 17],
    sectors: [1, 1, secs - 2],
  });
  const course = {
    length: 20,
    path: [
      [0, 0],
      [1, 0],
      [1, 2],
      [0, 0],
    ],
    cars: {
      7: { laps: { 1: profile(4) } },
      9: { laps: { 1: profile(5) } },
    },
  };
  return { cars, course, a, get: () => comparisonPair(course, cars, cars[0], a, { car: 9, lap: 1 }) };
}
test("same lap number on two cars keeps the independent frame origins and finish precision", () => {
  const { get, cars } = fixture();
  for (const c of cars) {
    c.samples = [0, 1, 2, 3, 4].map((i) => ({ frame: c.laps[0].start_frame + i, observed: true }));
  }
  const { a, b } = get();
  const left = align(a),
    right = align(b);
  assert.deepEqual(
    left.samples.map((s) => s.frame),
    [400, 401, 402, 404],
  );
  assert.deepEqual(
    right.samples.map((s) => s.frame),
    [1300, 1301, 1302, 1304],
  );
  assert.equal(left.times.at(-1), 4.00003);
  assert.equal(a.profile.time.at(-1), 4);
});
test("incomplete or mismatched lap data leaves session review available", () => {
  const { get, cars, course, a } = fixture();
  assert.equal(comparisonPair(course, cars, cars[0], a, { car: 7, lap: 1 }), undefined);
  assert.equal(comparisonPair(undefined, cars, cars[0], a, { car: 9, lap: 1 }), undefined);
  const profile = course.cars[9].laps[1];
  profile.time[2] = 0;
  assert.equal(get(), undefined);
  profile.time[2] = 2.5;
  profile.speed.pop();
  assert.equal(get(), undefined);
  delete course.cars[9].laps[1];
  assert.equal(get(), undefined);
});
test("gaps and predictions never acquire measured telemetry", () => {
  const { get, cars } = fixture();
  cars[0].samples = [399, 400, 402, 404, 405].map((frame) => ({
    frame,
    observed: frame !== 402,
    g_lat: -1.2,
    accel: 2,
  }));
  const run = align(get().a);
  assert.deepEqual(
    run.rows.map((s) => s.frame),
    [400, 402, 404],
  );
  assert.deepEqual(channelData(run, "Speed", "km/h"), [16.09344, null, null, 17]);
  assert.equal(channelData(run, "Speed", "mph")[0], 10);
  assert.deepEqual(channelData(run, "Accel", "mph"), [2, null, null, 2]);
  assert.deepEqual(channelData(run, "Lateral G", "km/h"), [-1.2, null, null, -1.2]);
});
test("map preserves aspect ratio, skips unobserved outliers and breaks at corrections", () => {
  const rows = [0, 1, 2, 3, 4].map((frame) => ({
    frame,
    world: frame === 2 ? [5000, 9000] : [frame, frame],
    observed: frame !== 2,
    state: frame === 4 ? "corrected" : "tracked",
  }));
  const project = mapProjection(
    [
      [0, 0],
      [4, 4],
    ],
    [rows],
  );
  assert.deepEqual(project([2, 2]), [300, 206]);
  assert.deepEqual(project([0, 0]), [150, 56]);
  assert.equal(worldLine(rows, project).match(/M/g).length, 3);
  assert.equal(closestIndex([undefined, [10, 10], [15, 5]], [16, 7]), 2);
  assert.equal(closestIndex([undefined, [10, 10]], [160, 160]), undefined);
});
