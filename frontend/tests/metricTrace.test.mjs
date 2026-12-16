import test from "node:test";
import assert from "node:assert/strict";
import {
  metricTrace,
  brakeColor,
  nearestPoint,
} from "../src/replay/metricTrace.ts";

const sample = (frame, changes = {}) => ({
  frame,
  observed: true,
  bev: [frame, 0],
  state: "tracked",
  accel: -5,
  phase: "decel",
  ...changes,
});
const run = (count, first = 0) =>
  Array.from({ length: count }, (_, i) => sample(first + i));

test("Both map layers use the requested lap and original recording frame numbers", () => {
  const rows = run(20, 730);
  const points = metricTrace(rows, 60, { start_frame: 734, end_frame: 745 });
  assert.equal(points.length, 12);
  assert.equal(points[0].sample.frame, 734);
  assert.equal(points.at(-1).sample.frame, 745);
  assert.equal(points[0].xy[0], 734);
  assert.equal(points.at(-1).xy[0], 745);
  assert.equal(nearestPoint(points, 740, 0, 1)?.sample.frame, 740);
  assert.equal(nearestPoint(points, 800, 0, 5), undefined);
  assert.deepEqual(rows[4].bev, [734, 0]);
});

test("Braking requires sustained observed deceleration at the recording rate", () => {
  assert(metricTrace(run(4), 60).every((p) => !p.braking));
  assert(metricTrace(run(5), 60).every((p) => p.braking));
  assert(metricTrace(run(4), 30).every((p) => p.braking));
  for (const changes of [
    { accel: null },
    { phase: "steady" },
    { accel: -1.49 },
    { accel: NaN },
    { accel: 4 },
  ]) {
    assert(
      metricTrace(
        run(8).map((s) => ({ ...s, ...changes })),
        60,
      ).every((p) => !p.braking),
    );
  }
  assert.equal(brakeColor(1.5), "rgb(255,204,102)");
  assert.equal(brakeColor(15), "rgb(255,51,72)");
});

test("Corrections and missing points break the line and reset the brake filter", () => {
  const rows = [
    ...run(3),
    sample(3, { observed: false }),
    ...run(3, 4),
    sample(7, { bev: null }),
    ...run(3, 8),
    ...run(3, 50),
    sample(53, { state: "corrected", bev: [880, 0] }),
    sample(54, { bev: [NaN, 0] }),
  ];
  const points = metricTrace(rows, 60);
  assert.deepEqual(
    points.filter((p) => !p.join).map((p) => p.sample.frame),
    [0, 4, 8, 50, 53],
  );
  assert(points.every((p) => !p.braking));
  assert.deepEqual(points.at(-1).xy, [880, 0]);
  assert.deepEqual(metricTrace([], 30), []);
});
