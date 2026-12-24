import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { nextHint, steps } from "../src/guide/flow.ts";
import {
  crossing,
  misplaced,
  onCrossing,
  tilePoint,
  stage,
  tileGrid,
} from "../src/guide/tileScene.ts";
import { practicePoints, racingLine } from "../src/guide/racingLine.ts";

test("Calibration practice uses the same tile on the camera and overhead map", () => {
  const width = (row, flat) =>
    tilePoint(6, row, flat)[0] - tilePoint(5, row, flat)[0];
  assert.deepEqual(crossing, tilePoint(5, 3));
  for (const flat of [false, true])
    assert(
      tileGrid(flat).tile.includes(String(tilePoint(5, 3, flat))),
      "The practice point is a corner of the highlighted tile",
    );
  assert.equal(width(0, true), width(4, true));
  assert.equal(width(3, true), tilePoint(5, 3, true)[1] - tilePoint(5, 2, true)[1]);
  assert(width(0, false) < width(4, false));
});

test("Every drawn mark and the speed line stay on the pictures", () => {
  const inside = ([x, y]) =>
    x > 0 && x < stage.width && y > 0 && y < stage.height;
  assert([crossing, misplaced, tileGrid(false).middle].every(inside));
  assert(racingLine.every(inside));
  assert(racingLine.every(([, , speed]) => speed >= 0 && speed <= 1));
});

test("The straight and hairpin controls show the fastest and slowest examples", () => {
  const speeds = racingLine.map(([, , speed]) => speed);
  assert.equal(speeds[practicePoints.straight], Math.max(...speeds));
  assert.equal(speeds[practicePoints.hairpin], Math.min(...speeds));
  assert(speeds[practicePoints.straight] > speeds[practicePoints.hairpin]);
});

test("A practice drag must land near the marked intersection", () => {
  assert.equal(onCrossing(misplaced), false);
  assert.equal(onCrossing(crossing), true);
  assert.equal(onCrossing([crossing[0] + 5, crossing[1] - 6]), true);
  assert.equal(onCrossing(tilePoint(5, 2)), false);
});

test("The illustrated exercise follows the order of the interactive guide", () => {
  const file = new URL("../../docs/Practice.md", import.meta.url);
  const headings = [...readFileSync(file, "utf8").matchAll(/^## (\d+)\. (.+)$/gm)];
  assert.deepEqual(
    headings.map(([, number, name]) => [Number(number), name]),
    steps.map((name, index) => [index + 1, name]),
  );
});

test("The shared desktop guide teaches the same steps in the same order", () => {
  const file = new URL("../../apps/guide/steps.txt", import.meta.url);
  const headings = [...readFileSync(file, "utf8").matchAll(/^(\d+) +(.+)$/gm)];
  assert.deepEqual(
    headings.map(([, number, name]) => [Number(number), name]),
    steps.map((name, index) => [index + 1, name]),
  );
});

const fresh = {
  mode: "select",
  trackGuided: false,
  returnToReport: false,
  longVideo: false,
  ranged: false,
  grid: "searching",
  corners: 0,
  calibrated: false,
  finishPoints: 0,
  lineSaved: false,
  changed: false,
  lineChanged: false,
  cars: 0,
  tracking: false,
  laps: 0,
  detector: true,
};
const scale = { ...fresh, calibrated: true, corners: 4, grid: "manual" };
const timed = { ...scale, finishPoints: 2, lineSaved: true };
const hint = (state, keep = false) => nextHint({ ...fresh, ...state }, keep);

test("Lessons follow the recording workflow, including finish placement during tracking", () => {
  const map = { ...scale, mode: "scale", trackGuided: true };
  const sequence = [
    "Video",
    hint(map).step,
    hint(scale).step,
    hint({ ...scale, cars: 2, tracking: true }).step,
    hint({ ...timed, mode: "review", laps: 2 }).step,
  ];
  assert.deepEqual(sequence, [...steps]);
  assert.equal(hint(map).action, "track");
  assert.equal(hint({ ...map, returnToReport: true }).label, "Back to Run analysis");
  assert.equal(hint({ ...scale, tracking: true }).action, undefined);
  assert.equal(hint({ ...timed, tracking: true }).step, "Cars");
});

test("A short range is optional and the start is set before car selection", () => {
  const long = { ...scale, longVideo: true };
  assert.equal(hint(long).action, "range");
  assert.equal(hint(long).label, "Keep full video");
  assert.equal(hint({ ...long, clipped: true }).label, "Keep full clip");
  assert.equal(hint(long, true).action, undefined);
  assert.equal(hint({ ...long, ranged: true }).action, undefined);
  assert.equal(hint({ ...long, cars: 1 }).action, undefined);
  assert.equal(hint({ ...long, mode: "scale" }).step, "Scale");
});

test("Scans and manual edits stay in the current editor", () => {
  const scan = { mode: "scale", trackGuided: true };
  assert.equal(hint(scan).action, undefined);
  assert.equal(hint({ ...scan, grid: "ready" }).action, undefined);
  assert.equal(hint({ ...scan, calibrated: true }).action, undefined);
  assert.equal(hint({ ...scale, changed: true }).action, "grid");
  assert.match(hint({ ...scale, mode: "scale", changed: true }).text, /save/);
  assert.equal(hint({ ...scale, finishPoints: 1 }).action, "finish");
  assert.equal(hint({ ...timed, changed: true, lineChanged: true }).action, "finish");
  assert.equal(hint({ ...timed, mode: "finish" }).step, "Finish");
});

test("Skipping the map still allows manual selection and a timed lap", () => {
  assert.match(hint({ detector: false }).text, /draw a tight box/);
  assert.equal(hint({ mode: "review" }).action, "finish");
  const camera = { mode: "review", lineSaved: true, finishPoints: 2 };
  assert.match(hint(camera).text, /two crossings/);
  assert.equal(hint({ ...camera, laps: 1 }).action, "grid");
  assert.equal(hint({ ...timed, mode: "review", laps: 2 }).action, undefined);
});
