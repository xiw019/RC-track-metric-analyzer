import assert from "node:assert/strict";
import test from "node:test";
import { frameNavigation, nearbyFrames, summarizeFrames } from "../src/replay/frameData.ts";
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

test("Gap navigation keeps absolute boundaries and favors the current or adjacent gap for repair", () => {
  const summary = summarizeFrames([
    point(900), { frame: 901, observed: false }, point(902), point(903), point(904),
    point(1000000), point(1000001), point(1000003),
  ], 900, 1000003);
  const [first, long, last] = summary.gaps;
  for (const [frame, inside, previousFrame, after, target] of [
    [899, false, undefined, first, long],
    [900, false, undefined, first, first],
    [901, true, 900, long, first],
    [902, false, 901, long, long],
    [905, true, 904, last, long],
    [999999, true, 904, last, long],
    [1000000, false, 905, last, long],
    [1000001, false, 905, last, last],
    [1000002, true, 1000001, undefined, last],
    [1000003, false, 1000002, undefined, long],
  ]) {
    const nav = frameNavigation(summary, frame, long);
    assert.deepEqual({ ...nav, inside: !!nav.inside },
      { inside, previousFrame, after, target, nextMatch: undefined }, `F${frame}`);
  }
  assert.equal(frameNavigation(summary, 1000000, undefined).target, first);
  const empty = summarizeFrames([], 0, 10);
  assert.equal(frameNavigation(empty, 0, undefined).previousFrame, -1);
});

test("ReID jumps strictly forward and wraps to frame zero even without gaps", () => {
  const rows = [0, 1, 2, 3, 4].map((frame) => ({ ...point(frame), reidentified: frame % 2 === 0 }));
  const summary = summarizeFrames(rows, 0, 4);
  for (const [frame, next] of [[-1, 0], [0, 2], [1, 2], [2, 4], [4, 0], [5, 0]]) {
    const nav = frameNavigation(summary, frame, undefined);
    assert.equal(nav.nextMatch, next);
    assert.equal(nav.previousFrame, undefined);
    assert.equal(nav.after, undefined);
    assert.equal(nav.target, undefined);
  }
});

test("Late playback seeks inspect only a bounded number of gaps and matches", () => {
  const rows = Array.from({ length: 8192 }, (_, i) => ({ ...point(2 * i), reidentified: true }));
  const summary = summarizeFrames(rows, 0, 16383);
  let reads = 0;
  const counted = (items) => new Proxy(items, {
    get(list, key) {
      if (typeof key === "string" && /^\d+$/.test(key)) reads++;
      return list[key];
    },
  });
  const index = { ...summary, gaps: counted(summary.gaps), matches: counted(summary.matches) };
  const nav = frameNavigation(index, 16381, undefined);
  assert.equal(nav.previousFrame, 16380);
  assert.equal(nav.nextMatch, 16382);
  // Allow two binary searches and their neighbors without relying on wall-clock timings.
  assert.ok(reads < 64, `Read ${reads} entries for one seek`);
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

test("Player and monitor share one scan only for the same track and interval", () => {
  const rows = [point(1), point(4)];
  const full = summarizeFrames(rows, 1, 4);
  const lap = frameRange(rows, 1, 2);
  assert.deepEqual(summarizeFrames(lap, 1, 2).gaps, [{ from: 2, to: 2 }]);
  assert.equal(summarizeFrames(rows, 1, 4), full);
  assert.deepEqual(summarizeFrames(rows, 1, 2).gaps, [{ from: 2, to: 2 }]);
  assert.deepEqual(summarizeFrames(rows, 1, 4), full);
  assert.deepEqual(summarizeFrames([point(1), point(2), point(4)], 1, 4).gaps, [{ from: 3, to: 3 }]);
});
