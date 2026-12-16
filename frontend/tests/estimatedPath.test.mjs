import test from "node:test";
import assert from "node:assert/strict";
import {
  estimateGaps,
  estimatedPosition,
  between,
  nearestEstimate,
  drawEstimates,
} from "../src/replay/estimatedPath.ts";
import { metricTrace } from "../src/replay/metricTrace.ts";

const row = (frame, x, overrides = {}) => ({
  frame,
  x,
  y: 10,
  bev: [x, 10],
  observed: true,
  bbox: [x, 10, 24, 11],
  state: "tracked",
  ...overrides,
});
const hidden = (frame) =>
  row(frame, 999, {
    observed: false,
    bev: null,
    state: "predicted",
    speed: null,
    recovery: { x: 10, y: 2 },
  });
const estimate = (rows) => estimateGaps(rows, 60, 25, 150);

test("A prediction and an unconfirmed candidate never supply anchor positions", () => {
  const rows = [row(20, 10), hidden(21), row(22, 30)];
  const snapshot = structuredClone(rows);
  for (const gaps of [estimate(rows), estimateGaps(rows, 60, 25)]) {
    assert.deepEqual(estimatedPosition(gaps, 21), [20, 10]);
    assert.equal(estimatedPosition(gaps, 20), undefined);
    assert.equal(estimatedPosition(gaps, 22), undefined);
    assert.equal(nearestEstimate(gaps, 20, 11, 4), 21);
    assert.equal(nearestEstimate(gaps, 20, 40, 4), undefined);
  }
  assert.deepEqual(rows, snapshot);
});

test("Sparse clips keep frame time and require both sightings within half a second", () => {
  const gaps = estimate([row(100, 0), row(130, 90), row(161, 110)]);
  assert.equal(gaps.length, 1);
  assert.deepEqual(estimatedPosition(gaps, 110), [30, 10]);
  assert.equal(
    estimateGaps([row(100, 0), row(130, 90)], 30, 25, 150).length,
    0,
  );
  assert.deepEqual(estimate([hidden(1), row(2, 0), hidden(3)]), []);
  assert.deepEqual(between(gaps, 130, 165), []);
  assert.deepEqual(between(gaps, 102, 112), gaps);
});

test("Manual changes, impossible jumps and invalid projection leave breaks", () => {
  const a = row(1, 30);
  for (const end of [
    row(3, 60, { state: "corrected" }),
    row(3, 1800),
    row(3, 65, { bev: null }),
    row(3, 65, { bev: [NaN, 0] }),
  ])
    assert.deepEqual(estimate([a, hidden(2), end]), []);
  assert.deepEqual(
    estimate([a, hidden(2), { ...hidden(3), state: "corrected" }, row(4, 60)]),
    [],
  );
  assert.deepEqual(estimateGaps([a, row(3, 1900)], 60, null), []);
  assert.deepEqual(estimateGaps([a, row(3, 60)], 0, 25, 150), []);
});

test("A single missing frame gets a visible dash between the actual recorded endpoints", () => {
  const rows = [row(1, 1), row(2, 12), hidden(3), row(4, 26), row(5, 48)];
  const gaps = estimate(rows),
    pts = metricTrace(rows, 60);
  assert.deepEqual(pts[1].xy, gaps[0].from);
  assert.deepEqual(pts[2].xy, gaps[0].to);
  assert.equal(pts[2].join, false);
  const dashes = [];
  drawEstimates(
    {
      save() {},
      restore() {},
      moveTo() {},
      lineTo() {},
      beginPath() {},
      stroke() {},
      setLineDash(d) {
        if (d.length) dashes.push(d);
      },
    },
    gaps,
    5,
  );
  assert.equal(dashes.length, 1);
  assert(dashes[0][0] > 0 && dashes[0][0] * 2 < 14);
});
