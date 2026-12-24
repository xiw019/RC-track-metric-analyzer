import assert from "node:assert/strict";
import test from "node:test";
import { maskIssue } from "../src/calibration/maskGeometry.ts";

const outer = [[0, 0], [6, 0], [6, 6], [0, 6]];
const island = [[1, 1], [2, 1], [1, 2]];

test("Open marks have no closing edge until the driver closes the ring", () => {
  const draft = [[0, 0], [4, 0], [0, 3], [4, 3]];
  assert.equal(maskIssue({ outer: [], holes: [] }), undefined);
  for (let n = 1; n <= draft.length; n++)
    assert.equal(maskIssue({ outer: [], holes: [], draft: draft.slice(0, n) }), undefined);
  assert.ok(maskIssue({ outer: draft, holes: [] }));
  assert.ok(maskIssue({ outer: [], holes: [], draft: [[0, 0], [4, 3], [4, 0], [0, 3]] }));
});

test("Closed outlines reject repeats, backtracking and negligible area in either order", () => {
  for (const ring of [
    [...outer, outer[0]],
    [[0, 0], [3, 0], [1, 0], [3, 2], [0, 2]],
    [[0, 0], [0.01, 0], [0, 0.01]],
  ]) {
    assert.ok(maskIssue({ outer: ring, holes: [] }));
    assert.ok(maskIssue({ outer: ring.toReversed(), holes: [] }));
  }
  assert.equal(maskIssue({ outer: outer.toReversed(), holes: [island] }), undefined);
});

test("The minimum area follows the server's float32 contour coordinates", () => {
  const square = (x) => [[x, x], [x + 0.01, x], [x + 0.01, x + 0.01], [x, x + 0.01]];
  assert.ok(maskIssue({ outer: square(0), holes: [] }));
  assert.equal(maskIssue({ outer: square(10), holes: [] }), undefined);
});

test("Exclusion points and entire edges must stay strictly inside a concave outline", () => {
  const bay = [[0, 0], [6, 0], [6, 6], [4, 6], [4, 2], [2, 2], [2, 6], [0, 6]];
  for (const p of [[0, 1], [3, 3], [6, 6]]) assert.ok(maskIssue({ outer: bay, holes: [], draft: [p] }));
  const bridge = [[1, 4], [5, 4], [3, 1]];
  assert.ok(maskIssue({ outer: bay, holes: [], draft: bridge.slice(0, 2) }));
  assert.ok(maskIssue({ outer: bay, holes: [bridge] }));
  assert.equal(maskIssue({ outer, holes: [bridge] }), undefined);
  assert.ok(maskIssue({ outer, holes: [[[2, 1], [2, 0], [1, 2]]] }));
  assert.ok(maskIssue({ outer: [], holes: [island] }));
});

test("Floor coordinates must be finite and within the server's metre limits", () => {
  for (const x of [NaN, Infinity, -Infinity, -100001, 100001]) {
    assert.ok(maskIssue({ outer: [], holes: [], draft: [[x, 0]] }));
    assert.ok(maskIssue({ outer: [[0, x], ...outer.slice(1)], holes: [] }));
  }
  assert.equal(maskIssue({ outer: [], holes: [], draft: [[-100000, 100000]] }), undefined);
});

test("Run limits count in-progress points and islands without applying publication rules", () => {
  const holes = Array(16).fill(island);
  assert.equal(maskIssue({ outer, holes }), undefined);
  assert.ok(maskIssue({ outer, holes, draft: [[3, 3]] }));
  assert.ok(maskIssue({ outer, holes: [...holes, island] }));
  const ring = (n, radius) => Array.from({ length: n }, (_, i) => {
    const angle = 2 * Math.PI * i / n;
    return [radius * Math.cos(angle), radius * Math.sin(angle)];
  });
  const full = { outer: ring(128, 10), holes: Array(3).fill(ring(128, 1)) };
  assert.equal(maskIssue(full), undefined);
  assert.ok(maskIssue({ ...full, draft: [[2, 2]] }));
  assert.ok(maskIssue({ outer: ring(129, 10), holes: [] }));
});
