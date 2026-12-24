import test from "node:test";
import assert from "node:assert/strict";
import {
  metricTrace,
  playbackSection,
  nearestPoint,
} from "../src/replay/metricTrace.ts";

import { frameRange, overheadSamples, sampleAtFrame } from "../src/replay/paths.ts";
import { trendFor, trends, speedFraction } from "../src/replay/speedColors.ts";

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

test("Speed follows playback across crossings and seeks in either direction", () => {
  const first = {
    lap_number: 1,
    start_frame: 105,
    end_frame: 116,
    lap_time: 1.1,
  };
  const second = {
    lap_number: 2,
    start_frame: 116,
    end_frame: 132,
    lap_time: 1.6,
  };
  const car = { samples: run(40, 100), laps: [first, second] };
  const current = (frame, selected) => playbackSection(car, frame, selected);
  assert.equal(current(116).lap, second);
  assert.equal(current(115).lap, first);
  assert.equal(current(116, first).lap, first);
  assert.equal(current(117, first).lap, second);
  assert.equal(current(132).lap, second);
  const points = metricTrace(car.samples, current(125).bounds);
  assert.equal(points[0].sample.frame, 116);
  assert.equal(points.at(-1).sample.frame, 132);
});

test("Overhead windows keep sparse observations and stop across corrections", () => {
  const samples = [
    sample(1), sample(2, { observed: false }), sample(3, { bev: [NaN, 2] }),
    sample(4), sample(5, { state: "corrected" }), sample(6), sample(90000),
  ];
  const points = overheadSamples(samples);
  assert.equal(overheadSamples(samples), points);
  const visible = frameRange(points, 2, 6);
  assert.deepEqual(visible.map((s) => s.frame), [4, 5, 6]);
  assert.equal(sampleAtFrame(visible, 3), null);
  assert.equal(sampleAtFrame(visible, 6), samples[5]);
  assert.equal(sampleAtFrame(visible, 90000), null);
  assert.deepEqual(metricTrace(samples).map((p) => p.join), [false, false, false, true, false]);
});

test("Partial laps never show the fastest lap or the full recording", () => {
  const car = {
    samples: run(50, 200),
    laps: [
      { start_frame: 210, end_frame: 220 },
      { start_frame: 230, end_frame: 240 },
    ],
  };
  for (const [frame, start_frame, end_frame] of [
    [204, 200, 210],
    [225, 220, 230],
    [241, 240, 249],
  ]) {
    const section = playbackSection(car, frame);
    assert.equal(section.lap, undefined);
    assert.deepEqual(section.bounds, { start_frame, end_frame });
  }
  assert.equal(playbackSection({ ...car, laps: [] }, 225).bounds, undefined);
});

test("The requested lap keeps original recording frame numbers", () => {
  const rows = run(20, 730);
  const points = metricTrace(rows, { start_frame: 734, end_frame: 745 });
  assert.equal(points.length, 12);
  assert.equal(points[0].sample.frame, 734);
  assert.equal(points.at(-1).sample.frame, 745);
  assert.equal(points[0].xy[0], 734);
  assert.equal(points.at(-1).xy[0], 745);
  assert.equal(nearestPoint(points, 740, 0, 1)?.sample.frame, 740);
  assert.equal(nearestPoint(points, 800, 0, 5), undefined);
  assert.deepEqual(rows[4].bev, [734, 0]);
});

test("A fixed speed can accompany different acceleration phases", () => {
  const rows = [
    { phase: "accel", accel: 4 },
    { phase: "steady", accel: 0 },
    { phase: "decel", accel: -4 },
    { phase: null, accel: null },
    { phase: "decel", accel: NaN },
  ].map((row, i) => sample(i, { ...row, speed: 12 }));
  const points = metricTrace(rows);
  assert(points.every((p) => speedFraction(p.sample.speed, 24) === 0.5));
  assert.deepEqual(points.map((p) => trendFor(p.sample)), [
    trends.accel, trends.steady, trends.decel, trends.unknown, trends.unknown,
  ]);
});

test("Corrections and missing points break the line", () => {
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
  const points = metricTrace(rows);
  assert.deepEqual(
    points.filter((p) => !p.join).map((p) => p.sample.frame),
    [0, 4, 8, 50, 53],
  );
  assert.deepEqual(points.at(-1).xy, [880, 0]);
  assert.deepEqual(metricTrace([]), []);
});
