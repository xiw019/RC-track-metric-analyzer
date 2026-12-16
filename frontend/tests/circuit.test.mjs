import test from "node:test";
import assert from "node:assert/strict";
import { circuitGrid, reconstruct, resolution } from "../src/replay/circuit.ts";

const view = {
  gridOrigin: [135, 220],
  ppm: 160,
  fit: { method: "grid", used: 32, rms_cm: 2 },
};
const outer = [
  [-0.96, -1.51],
  [3, -1.49],
  [3, 1.5],
  [-1, 1.5],
];
const grid = circuitGrid(view, outer);

test("The circuit uses the same floor origin and scale as the recorded path", () => {
  assert.deepEqual(grid, { origin: [-25, -20], pitch: 80, cols: 8, rows: 6 });
  for (const fit of [
    null,
    { ...view.fit, method: "board" },
    { ...view.fit, used: 6 },
    { ...view.fit, rms_cm: 8 },
  ])
    assert.equal(circuitGrid({ ...view, fit }, outer), undefined);
  assert.equal(circuitGrid(view), undefined);
  assert.equal(
    circuitGrid(view, [
      [0, 0],
      [250, 250],
      [0, 250],
    ]),
    undefined,
  );
});

function photo({ gap = 0, inside = true, broken = false } = {}) {
  const width = (grid.cols + 2) * resolution,
    height = (grid.rows + 2) * resolution;
  const data = new Uint8ClampedArray(width * height * 4);
  function rail(x, y, vertical, red = false) {
    for (let i = 0; i < resolution; i++) {
      const p =
        ((y + 1) * resolution + (vertical ? i : 0)) * width +
        (x + 1) * resolution +
        (vertical ? 0 : i);
      data.set(red ? [185, 48, 70, 255] : [235, 235, 235, 255], 4 * p);
    }
  }
  for (let x = 0; x < grid.cols; x++) {
    if (!broken || x !== 4) rail(x, 0, false);
    if (x < grid.cols - Number(gap > 0)) rail(x, grid.rows, false);
    if (inside && x >= 2 && x < 6) rail(x, 3, false, true);
  }
  for (let y = 0; y < grid.rows; y++) {
    rail(0, y, true);
    if (y < grid.rows - gap) rail(grid.cols, y, true);
  }
  return { width, height, data };
}

test("Only a short missing corner with two supported sides is inferred", () => {
  const complete = reconstruct(grid, photo());
  assert.equal(complete.tiles.length, 48);
  assert.equal(complete.rails.length, 32);
  assert.ok(complete.rails.every((e) => !e.inferred));
  const clipped = reconstruct(grid, photo({ gap: 2 }));
  assert.equal(clipped.rails.filter((e) => e.inferred).length, 3);
  assert.equal(clipped.tiles.length, 48);
});

test("Open boundaries, blank images and a perimeter alone retain the plain path", () => {
  for (const config of [{ broken: true }, { gap: 3 }, { inside: false }]) {
    assert.equal(reconstruct(grid, photo(config)), undefined);
  }
  const blank = photo();
  blank.data.fill(0);
  assert.equal(reconstruct(grid, blank), undefined);
});

test("Track limits close a mat that has no outer rail", () => {
  const width = (grid.cols + 2) * resolution,
    height = (grid.rows + 2) * resolution;
  const data = new Uint8ClampedArray(width * height * 4);
  // Bright floor everywhere, a grey mat inside, rails inside the mat only.
  for (let p = 0; p < width * height; p++) data.set([240, 236, 228, 255], 4 * p);
  for (let y = 1; y < grid.rows - 1; y++)
    for (let x = 1; x < grid.cols - 1; x++)
      for (let v = 0; v < resolution; v++)
        for (let u = 0; u < resolution; u++)
          data.set([90, 92, 96, 255], 4 * (((y + 1) * resolution + v) * width + (x + 1) * resolution + u));
  function rail(x, y, vertical) {
    for (let i = 0; i < resolution; i++)
      data.set([235, 235, 235, 255], 4 * (((y + 1) * resolution + (vertical ? i : 0)) * width + (x + 1) * resolution + (vertical ? 0 : i)));
  }
  for (let x = 2; x < 6; x++) rail(x, 2, false), rail(x, 4, false);
  for (let y = 2; y < 4; y++) rail(2, y, true), rail(6, y, true);
  const image = { width, height, data };
  assert.equal(reconstruct(grid, image), undefined);
  const limits = [[0.5, 0.5], [grid.cols - 0.5, 0.5], [grid.cols - 0.5, grid.rows - 0.5], [0.5, grid.rows - 0.5]];
  const open = reconstruct(grid, image, limits);
  assert.equal(open.tiles.length, (grid.cols - 2) * (grid.rows - 2));
  // The 12 inner rails, plus the mat edge against the floor as the outline.
  const edge = ({ x, y, vertical }) =>
    vertical ? x === 1 || x === grid.cols - 1 : y === 1 || y === grid.rows - 1;
  assert.equal(open.rails.filter((e) => !edge(e)).length, 12);
  assert.equal(open.rails.filter(edge).length, 2 * (grid.cols - 2 + grid.rows - 2));
  // Bright floor inside the limits is never track.
  data.fill(240);
  assert.equal(reconstruct(grid, image, limits), undefined);
});
