import test from "node:test";
import assert from "node:assert/strict";
import { fastest, rankLaps } from "../src/analysis/workbench/selection.ts";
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
  summary: { peak_speed: 23, observed: 0.93 },
};
const result = {
  finish: { placed: true, default: false, world: [[0, 0], [2, 0]] },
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
const unplaced = { finish: { placed: false, default: false, world: null } };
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
  assert.equal(d.frames, v.frames);
  const { samples } = d.cars[0];
  assert.equal(samples.atFrame(0), null);
  assert.equal(samples.atFrame(61), null);
  const sample = samples.atFrame(60);
  assert.equal(sample, car.samples[0]);
  assert.equal(sample.x, 0);
  assert.equal(
    measuredSpeedColor(sample.speed, d.ceiling),
    speedColor(speedFraction(12, 24)),
  );
  assert.equal(trendFor(sample).color, trends.decel.color);
});
test("Replay keeps the world origin separate from the manual grid anchor", () => {
  const bird = { ...result.bird, gridOrigin: [15, 45], maskOrigin: [0.4, 0.2] };
  const replay = recordingSession(v, { ...result, bird });
  assert.deepEqual(replay.origin, [-10, -5]);
  assert.deepEqual(replay.bird.gridOrigin, [15, 45]);
  assert.deepEqual(recordingSession(v, result).origin, [0, 0]);
  assert.equal(recordingSession(v, { ...result, bird: undefined }).origin, undefined);
});
test("The overhead map draws the line of the driver, else the default line at its floor position", () => {
  const world = [[1, 2], [1, 3]];
  const bird = { ...result.bird, maskOrigin: [0.4, 0.2] };
  const draw = (changes, drawn = []) =>
    recordingSession(v, { ...result, bird: { ...bird, finish: drawn }, finish: { placed: true, default: true, world, ...changes } });
  const chosen = draw();
  assert.deepEqual(chosen.finish, [[15, 45], [15, 70]]);
  assert.equal(chosen.hasFinish, true);
  assert.deepEqual(chosen.bird.finish, [], "the editor still starts without a line");
  const drawn = [[4, 5], [6, 7]];
  assert.deepEqual(draw({ default: false }, drawn).finish, drawn);
  const none = draw({ placed: false, default: false, world: null });
  assert.deepEqual([none.finish, none.hasFinish], [[], false]);
});
test("The last 30 seconds of a three-hour recording keep the original clock", () => {
  const frames = 3 * 3600 * 60;
  const first = frames - 1800;
  const samples = Array.from({ length: 1800 }, (_, i) => ({
    frame: first + i,
    observed: true,
    speed: 0,
  }));
  const data = recordingSession(
    { ...v, frames, duration: 10800, fps: 60 },
    {
      ...unplaced,
      start_frame: first,
      end_frame: frames - 1,
      cars: [{
        ...car,
        samples,
        laps: [{ lap_number: 1, start_frame: first, end_frame: first + 600, lap_time: 10 }],
      }],
    },
  );
  assert.deepEqual([data.first, data.last, data.frames], [first, frames - 1, frames]);
  const [view] = data.cars;
  assert.equal(view.laps[0].start, 10770);
  assert.equal(view.laps[0].end, 10780);
  assert.equal(data.hasSpeed, true);
  assert.equal(view.samples.observed, samples);
  assert.equal(view.samples.range(first, frames), samples);
  assert.equal(view.samples.atFrame(0), null);
  assert.equal(view.samples.atFrame(first - 1), null);
  assert.equal(view.samples.atFrame(first), samples[0]);
  assert.equal(view.samples.atFrame(frames - 1), samples.at(-1));
  assert.equal(view.samples.atFrame(frames), null);
  assert.deepEqual([...view.samples.range(first, first + 600)], samples.slice(0, 600));
});
test("Sparse lap ranges exclude the finish frame and never interpolate missing readings", () => {
  const start = { frame: 8, observed: true, g_lat: 0.7, speed: null };
  const gap = { frame: 9, observed: false, g_lat: 1, speed: 20 };
  const before = { frame: 647998, observed: true, g_lat: 0.5, speed: NaN };
  const end = { frame: 647999, observed: true, g_lat: 0.3, speed: null };
  const rows = [start, gap, before, end];
  const index = frameIndex(rows);
  assert.equal(index.atFrame(9), null);
  assert.equal(index.atFrame(300000), null);
  assert.equal(index.atFrame(before.frame), before);
  assert.deepEqual(index.observed, [start, before, end]);
  assert.deepEqual([...index.range(start.frame, end.frame)], [start, before]);
  assert.deepEqual([...index.range(gap.frame, before.frame)], []);
  assert.deepEqual([...index.range(end.frame, end.frame)], []);
  assert.deepEqual([...index.range(end.frame, end.frame + 1)], [end]);
  const view = recordingSession({ ...v, frames: 648000 }, {
    ...unplaced, start_frame: 8, end_frame: end.frame, cars: [{ ...car, samples: rows, laps: [] }],
  });
  assert.equal(view.hasSpeed, false);
  assert.equal(view.cars[0].samples, index);
});
test("Unordered and repeated frames use the last observation without mutating the report", () => {
  const old = { frame: 40, observed: true, x: 1 };
  const first = { frame: 15, observed: true, x: 2 };
  const updated = { frame: 40, observed: true, x: 3 };
  const missing = { frame: 40, observed: false };
  const rows = Object.freeze([old, first, updated, missing]);
  const index = frameIndex(rows);
  assert.deepEqual(index.observed, [first, updated]);
  assert.equal(index.atFrame(40), updated);
  assert.equal(index.atFrame(15), first);
  assert.deepEqual([...index.range(0, 41)], [first, updated]);
  assert.deepEqual(rows, [old, first, updated, missing]);
});
test("Empty and entirely unobserved tracks never produce replay points", () => {
  for (const rows of [[], [{ observed: false, frame: 0, speed: 10 }]]) {
    const index = frameIndex(rows);
    assert.equal(index.atFrame(0), null);
    assert.deepEqual(index.observed, []);
    assert.deepEqual([...index.range(0, 60)], []);
  }
});
test("Reopening a report reuses measurements and reads the current calibration", () => {
  const original = recordingSession(v, result);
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
  const reopened = recordingSession({ ...v, calibration }, result);
  assert.equal(reopened.cars[0].samples, original.cars[0].samples);
  assert.equal(original.limits, undefined);
  assert.deepEqual(reopened.limits, outer);
  assert.equal(reopened.hasCalibration, true);
  assert.equal(reopened.hasFinish, true);
});
test("A corrected report replaces measurements and rescales the shared field", () => {
  const original = recordingSession(v, result);
  const updated = { ...car.samples[0], x: 9, speed: 42 };
  const corrected = recordingSession(v, {
    ...result,
    cars: [
      {
        ...car,
        name: "Blue",
        samples: [updated],
        laps: car.laps.slice(1),
        summary: { peak_speed: 42 },
      },
      { ...car, id: 8 },
    ],
  });
  const [blue, white] = corrected.cars;
  assert.equal(blue.name, "Blue");
  assert.notEqual(blue.samples, original.cars[0].samples);
  assert.equal(blue.samples.atFrame(60), updated);
  assert.equal(original.cars[0].samples.atFrame(60), car.samples[0]);
  assert.deepEqual(
    blue.laps.map((lap) => lap.n),
    [2],
  );
  assert.equal(white.samples, original.cars[0].samples);
  assert.equal(original.ceiling, 24);
  assert.equal(corrected.ceiling, 42);
  assert.equal(
    measuredSpeedColor(white.samples.atFrame(60).speed, corrected.ceiling),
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
  assert.equal(second.frames, 360);
  assert.equal(second.cars[0].laps[0].start, 1);
  assert.equal(first.frames, 240);
  assert.equal(first.cars[0].laps[0].start, 2);
});
test("Incomplete distance data keeps every car and timed lap on the timeline", () => {
  for (const change of [
    { bird: null },
    { chrono: null },
    { cars: [] },
  ]) {
    const input = { ...result, ...change };
    const data = recordingSession(v, input);
    assert.equal(data.basic, true);
    assert.deepEqual(
      data.cars.map((c) => c.laps.map((l) => l.n)),
      input.cars.map((c) => c.laps.map((l) => l.lap_number)),
    );
  }
  assert.deepEqual([null, undefined].map((bird) => recordingSession(v, { ...result, bird }).mapped), [false, false]);
});
test("Only the lap without distance data is left out of the comparison", () => {
  const bad = structuredClone(result);
  bad.chrono.cars["7"].laps["1"] = { ...trace, time: [] };
  const d = recordingSession(v, bad);
  assert.equal(d.basic, false);
  assert.deepEqual(d.cars[0].laps.map((lap) => lap.aligned), [false, true]);
  const ranked = rankLaps(d.cars);
  assert.deepEqual(ranked.rows.map(({ l }) => l.n), [2]);
  assert.deepEqual(ranked.indices, [1]);
});
test("A floor scale shows the map and G before any lap is complete", () => {
  const d = recordingSession(v, { ...result, chrono: null, cars: [{ ...car, laps: [] }] });
  assert.deepEqual([d.mapped, d.basic, d.path], [true, true, undefined]);
  assert.deepEqual(rankLaps(d.cars).order, []);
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
  assert.deepEqual([d.mapped, d.basic, d.hasSpeed], [true, false, true]);
  const ranked = rankLaps(d.cars);
  assert.deepEqual([ranked.indices, ranked.order], [[0, -1], [0]]);
  assert.deepEqual(fastest(ranked), [{ car: 0, lap: 0 }]);
  assert.deepEqual(
    d.cars.map((c) => c.laps.length),
    [2, 0],
  );
});
test("A corrupt trace cannot enter distance comparison", () => {
  const bad = structuredClone(result);
  bad.chrono.cars[7].laps[2] = { ...trace, speed: trace.speed.with(10, null) };
  assert.deepEqual(recordingSession(v, bad).cars[0].laps.map((lap) => lap.aligned), [true, false]);
  delete bad.chrono.cars;
  assert.equal(recordingSession(v, bad).basic, true);
  assert.equal(recordingSession(v, bad).cars[0].laps.length, 2);
});
