import assert from "node:assert/strict";
import test from "node:test";
import {
  calibrationFrame, enterEditor, initialNavigation, showAnalysis,
} from "../src/flow/navigation.ts";

const video = {};
const result = {};
// A saved result opens the analysis over the Cars step.
const report = { surface: "analysis", mode: "select", returnTo: "select" };

test("recordings open in analysis unless importing or tracking", () => {
  assert.deepEqual(initialNavigation({ video }), {
    surface: "analysis", mode: "scale", returnTo: "select",
  });
  assert.deepEqual(initialNavigation({ video, fresh: true }), {
    surface: "editor", mode: "scale", returnTo: "select",
  });
  assert.deepEqual(
    initialNavigation({ video: { calibration: { points: [{}] } }, job: {} }),
    { surface: "editor", mode: "select", returnTo: "select" },
  );
  assert.deepEqual(initialNavigation({ video, result }), report);
});

test("calibration follows the visible entry point even with pending car edits", () => {
  const cars = enterEditor(report, "select", true);
  const grid = enterEditor(cars, "scale", true);
  assert.equal(grid.returnTo, "select");
  assert.equal(enterEditor(grid, "finish", true).returnTo, "select");
  const covered = showAnalysis(cars);
  assert.deepEqual(covered, { ...cars, surface: "analysis" });
  for (const tool of ["scale", "finish"]) {
    const setup = enterEditor(covered, tool, true);
    assert.equal(setup.returnTo, "analysis");
    assert.equal(enterEditor(setup, "scale", true).returnTo, "analysis");
    assert.equal(enterEditor(covered, tool, false).returnTo, "select");
  }
  assert.deepEqual(showAnalysis(grid), { ...grid, surface: "analysis" });
  assert.equal(cars.surface, "editor");
});

test("a restored calibration keeps its destination until a new visit", () => {
  const draft = { mode: "finish", returnTo: "select" };
  const setup = initialNavigation({ video, result, draft });
  assert.deepEqual(setup, { surface: "analysis", ...draft });
  const resumed = initialNavigation({ video, fresh: true, draft });
  assert.equal(enterEditor(resumed, "scale", false).returnTo, "select");
  const grid = enterEditor(setup, "scale", true);
  assert.equal(enterEditor(grid, "finish", true).returnTo, "analysis");
});

test("grid preview and marks seek only their own absolute reference, including zero", () => {
  const cal = { points: [[0, 1]], reference: 125, finish: [[1, 1]], finish_reference: 176 };
  assert.equal(calibrationFrame("scale", cal, 0), 0);
  assert.equal(calibrationFrame("scale", cal), 125);
  assert.equal(calibrationFrame("finish", cal, 100), 176);
  assert.equal(calibrationFrame("finish", { ...cal, finish_reference: 0 }), 0);
  assert.equal(calibrationFrame("select", cal, 50), undefined);
  assert.equal(calibrationFrame("scale", { ...cal, points: [] }), undefined);
  assert.equal(calibrationFrame("finish", { ...cal, finish: [] }), undefined);
});
