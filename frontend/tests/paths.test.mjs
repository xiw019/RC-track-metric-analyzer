import assert from "node:assert/strict";
import test from "node:test";
import { nearbyFrames, summarizeFrames } from "../src/replay/frameData.ts";
import { bySamples, frameRange, sampleAtFrame, sessionTrace } from "../src/replay/paths.ts";

const point = (frame) => ({ frame, x: frame, y: 7, observed: true });

test("Metric map lookup returns an exact raw row even for an unobserved frame", () => {
  const rows = [point(900), { ...point(901), observed: false }, point(1400)];
  for (const frame of [899, 900, 901, 902, 1399, 1400, 1401])
    assert.equal(sampleAtFrame(rows, frame), frameRange(rows, frame, frame)[0] ?? null);
  const repeated = [point(0), point(2), { ...point(2), observed: false }, point(3)];
  assert.equal(sampleAtFrame(repeated, 2), repeated[1]);
  assert.equal(sampleAtFrame([], 0), null);
});

test("Range selection preserves inclusive bounds and sparse frame numbers", () => {
  const rows = [10, 11, 14, 17, 18, 32].map(point);
  for (let first = 8; first <= 34; first++) {
    for (let last = first - 1; last <= 34; last++) {
      assert.deepEqual(
        frameRange(rows, first, last),
        rows.filter((s) => s.frame >= first && s.frame <= last),
      );
    }
  }
  assert.equal(frameRange(rows, 10, 32), rows);
  assert.equal(frameRange(rows, 0, 40), rows);
  assert.deepEqual(frameRange([], 0, 0), []);
});

test("Switching cars reuses geometry until the analysis changes", () => {
  const green = [point(5), point(6)];
  const red = [point(5), point(7)];
  const path = sessionTrace(green);
  assert.notEqual(path, sessionTrace(red));
  assert.equal(path, sessionTrace(green));
  const corrected = [point(5), { ...point(6), x: 90 }];
  assert.equal(sessionTrace(corrected).d, "M5.0 7.0 L90.0 7.0");
  assert.equal(path.d, "M5.0 7.0 L6.0 7.0");
});

test("Missing frames, corrections and recovery dots stay separate", () => {
  const rows = [
    point(1),
    { frame: 2, observed: false, recovery: { x: 12, y: 4 } },
    { frame: 3, observed: false },
    point(4),
    { ...point(5), state: "corrected" },
    point(6),
    point(10),
  ];
  assert.deepEqual(sessionTrace(rows), {
    d: "M1.0 7.0 M4.0 7.0 M5.0 7.0 L6.0 7.0 M10.0 7.0",
    dots: "M12.0 4.0l.01 0",
  });
  assert.deepEqual(summarizeFrames(rows, 1, 10).gaps, [
    { from: 2, to: 3 }, { from: 7, to: 9 },
  ]);
});

test("Missing rows and predictions share gap markers, only recorded misses can be scanned", () => {
  const rows = [
    point(8), point(10), { frame: 12, observed: false, recovery: {} },
    { ...point(13), reidentified: true }, point(13), point(20),
  ];
  assert.deepEqual(summarizeFrames(rows, 9, 14), {
    gaps: [{ from: 9, to: 9 }, { from: 11, to: 12 }, { from: 14, to: 14 }],
    missing: 1, omitted: 3, candidates: 1, matches: [13],
  });
  assert.deepEqual(summarizeFrames([], 100, 999999), {
    gaps: [{ from: 100, to: 999999 }], missing: 0, omitted: 999900, candidates: 0, matches: [],
  });
});

test("Frame details stay in the clip and show absent rows without borrowing a neighbor", () => {
  const rows = [point(10), point(15), point(900000)];
  const short = nearbyFrames(rows, 11, 10, 12);
  assert.deepEqual(short.map((r) => r.frame), [10, 11, 12]);
  assert.deepEqual(short.map((r) => r.sample), [rows[0], undefined, undefined]);
  for (const frame of [10, 17, 657891, 900000]) {
    const group = nearbyFrames(rows, frame, 10, 900000);
    assert.equal(group.length, 7);
    assert.ok(group.some((r) => r.frame === frame));
    for (const r of group) assert.equal(r.sample, rows.find((s) => s.frame === r.frame));
  }
});

test("Chart builders cache empty results and keep their settings independent", () => {
  let builds = 0;
  const empty = bySamples(() => {
    builds++;
    return null;
  });
  const other = bySamples(() => 32);
  const rows = [];
  assert.equal(empty(rows), null);
  assert.equal(other(rows), 32);
  assert.equal(empty(rows), null);
  assert.equal(builds, 1);
});
