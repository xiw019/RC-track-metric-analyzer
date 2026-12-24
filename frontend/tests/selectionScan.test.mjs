import assert from "node:assert/strict";
import test from "node:test";
import {
  placeSelection,
  scanAtFrame,
  selectionFrame,
  selectionTarget,
  visibleScan,
} from "../src/analysis/selection.ts";

const candidates = [
  { x: 40, y: 30, bbox: [30, 20, 20, 20], score: 0.94 },
  { x: 90, y: 50, bbox: [80, 40, 20, 20], score: 0.88 },
];

const paused = (search, frame, target) =>
  visibleScan(search, frame, target, "select", false, false);

test("only a full video without cars scans at the playhead", () => {
  assert.equal(selectionFrame(31, 0, false, 0), 31);
  assert.equal(selectionFrame(31, 0, false, 1), 0);
  assert.equal(selectionFrame(31, 0, true, 0), 0);
  assert.equal(selectionFrame(99, 100, true, 0), 100);
  assert.equal(selectionFrame(180, 100, true, 6), 100);
});

test("scrubbing back after moving the car boxes cannot reveal the old scan", () => {
  const search = { frame: 0, candidates };
  assert.equal(paused(search, 0, 0), search);
  const moved = selectionFrame(0, 20, true, 1);
  assert.equal(paused(search, 0, moved), null);
  assert.equal(paused(search, 20, moved), null);
  // Removing the last car leaves the selected range intact.
  assert.equal(paused(search, 0, selectionFrame(0, 20, true, 0)), null);
});

test("manual drawing hides detections until Escape on the same frame", () => {
  const search = { frame: 20, candidates };
  assert.equal(paused(search, 20, 20), search);
  assert.equal(visibleScan(search, 20, 20, "select", false, true), null);
  assert.equal(paused(search, 20, 20), search);
});

test("moving the start back to zero discards scans even after removing every car", () => {
  const search = { frame: 20, candidates };
  const cleared = scanAtFrame(search, 0);
  assert.equal(cleared, null);
  const unpinned = selectionFrame(20, 0, false, 0);
  assert.equal(paused(cleared, 20, unpinned), null);
  assert.equal(scanAtFrame(null, 0), null);
});

test("a first pick that moves the start keeps the other cars at that frame available", () => {
  const search = { frame: 20, candidates };
  let cars = [];
  let start = 0;
  for (const candidate of candidates) {
    const target = selectionFrame(20, start, start > 0, cars.length);
    const scan = paused(search, 20, target);
    assert.equal(scan, search);
    const unpicked = scan.candidates.filter(
      (s) => !selectionTarget(cars, s.bbox),
    );
    assert.equal(unpicked[0], candidate);
    cars = placeSelection({
      video: { width: 160, height: 90 },
      cars,
      sameFrame: start === 20,
      x: candidate.x,
      y: candidate.y,
      box: candidate.bbox,
      detected: true,
    }).cars;
    start = 20;
    assert.equal(scanAtFrame(search, start), search);
  }
  assert.deepEqual(
    cars.map((car) => car.bbox),
    candidates.map((s) => s.bbox),
  );
});

test("playback, scrubbing and other tools hide scans without losing an empty result", () => {
  const search = { frame: 125, candidates: [] };
  assert.equal(paused(null, 125, 125), null);
  assert.equal(visibleScan(search, 125, 125, "select", true, false), null);
  assert.equal(paused(search, 126, 125), null);
  for (const mode of ["review", "finish", "scale"])
    assert.equal(visibleScan(search, 125, 125, mode, false, false), null);
  assert.equal(paused(search, 125, 125), search);
});
