import assert from "node:assert/strict";
import test from "node:test";
import { cameraCrop, cameraTags, trackingStatus } from "../src/replay/tracking.ts";

const size = { width: 1920, height: 1080 };
const view = { left: 0, top: 0, right: size.width, bottom: size.height };
function sample(frame, x, y, width = 50) {
  return {
    frame,
    x,
    y,
    observed: true,
    state: "tracked",
    bbox: [x - width / 2, y - 15, width, 30],
  };
}

test("Crops use source frame numbers and remain inside the image at every edge", () => {
  const rows = [sample(800, 5, 5), sample(801, 1918, 1079)];
  assert.equal(cameraCrop(rows, 0, size), null);
  assert.deepEqual(cameraCrop(rows, 800, size), {
    x: 0,
    y: 0,
    width: 80,
    height: 60,
  });
  assert.deepEqual(cameraCrop(rows, 801, size), {
    x: 1840,
    y: 1020,
    width: 80,
    height: 60,
  });
  assert.equal(cameraCrop(rows, 802, size), null);
});

test("Crops and tags resume on the actual frame and never smooth across a missing row", () => {
  const rows = [sample(831, 500, 500, 120), sample(840, 620, 500)];
  const cars = [{ id: 5, samples: rows }];
  assert.equal(cameraCrop(rows, 832, size), null);
  assert.equal(cameraTags(cars, 832, 1, view).size, 0);
  assert.deepEqual(cameraCrop(rows, 840, size), cameraCrop(rows.slice(1), 840, size));
  assert.equal(cameraCrop(rows, 840, size).width, 80);
  assert.deepEqual([...cameraTags(cars, 840, 1, view).keys()], [5]);
});

test("Predictions and unconfirmed candidates never supply a car image", () => {
  const row = { ...sample(100, 500, 600), observed: false, state: "lost" };
  assert.equal(trackingStatus(null), "No data");
  assert.equal(trackingStatus(row), "Lost");
  for (const state of ["lost", "predicted", "candidate"]) {
    assert.equal(cameraCrop([{ ...row, state }], 100, size), null);
  }
  const candidate = { ...row, recovery: { x: 200, y: 400 } };
  assert.equal(trackingStatus(candidate), "RF candidate");
  assert.equal(cameraCrop([candidate], 100, size), null);
});

test("Zoom smoothing follows the current position and resets after a gap or correction", () => {
  const rows = [sample(20, 400, 500, 90), sample(21, 620, 500)];
  const crop = cameraCrop(rows, 21, size);
  assert.ok(crop.width > 80 && crop.width < 144);
  assert.equal(crop.x + crop.width / 2, 620);
  rows[0].observed = false;
  assert.equal(cameraCrop(rows, 21, size).width, 80);
  rows[0].observed = true;
  rows[1].state = "corrected";
  assert.equal(cameraCrop(rows, 21, size).width, 80);
});

test("Nearby cars keep separate tags with stable identities in a zoomed view", () => {
  const cars = [2, 5, 6].map((id, i) => ({
    id,
    samples: [sample(21, 200 + i * 10, 200)],
  }));
  const bounds = { ...view, left: 150, top: 175, right: 490, bottom: 380 };
  const tags = cameraTags(cars, 21, 1, bounds);
  assert.deepEqual([...tags.keys()], [2, 5, 6]);
  for (const a of tags.values()) {
    assert.ok(a.y >= bounds.top + 10 && a.y <= bounds.bottom - 10);
    assert.ok(a.x >= bounds.left + 13 && a.x <= bounds.right - 13);
    for (const b of tags.values()) {
      if (a !== b)
        assert.ok(Math.abs(a.x - b.x) >= 24 || Math.abs(a.y - b.y) >= 20);
    }
  }
  cars[1].samples[0].observed = false;
  assert.deepEqual([...cameraTags(cars, 21, 1, bounds).keys()], [2, 6]);
});
