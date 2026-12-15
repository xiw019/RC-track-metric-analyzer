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
import { racingLine } from "../src/guide/racingLine.ts";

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

test("A practice drag must land near the marked intersection", () => {
  assert.equal(onCrossing(misplaced), false);
  assert.equal(onCrossing(crossing), true);
  assert.equal(onCrossing([crossing[0] + 5, crossing[1] - 6]), true);
  assert.equal(onCrossing(tilePoint(5, 2)), false);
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

test("Import, scale, gate, car selection and replay follow the recording", () => {
  const sequence = [
    { longVideo: true },
    { ranged: true, grid: "ready" },
    scale,
    timed,
    { ...timed, mode: "review", laps: 2 },
  ];
  assert.deepEqual(
    sequence.map((s) => hint(s).step),
    [...steps],
  );
  assert.deepEqual(
    sequence.map((s) => hint(s).action),
    ["range", "grid", "finish", undefined, undefined],
  );
});

test("Keeping the full video or choosing an interval moves on without changing the range", () => {
  const long = { longVideo: true, grid: "ready" };
  assert.equal(hint(long, true).action, "grid");
  assert.equal(hint({ ...long, ranged: true }).action, "grid");
  assert.equal(hint({ ...long, cars: 1 }).step, "Scale");
  assert.equal(hint(long).action, "range");
});

test("A pending scan is never interrupted by an invitation to open the editor", () => {
  assert.equal(hint({}).action, undefined);
  assert.equal(hint({ mode: "scale" }).action, undefined);
  assert.equal(hint({ grid: "ready" }).action, "grid");
  assert.equal(hint({ grid: "manual" }).action, "grid");
  assert.equal(
    hint({ grid: "manual", mode: "scale", corners: 2 }).action,
    undefined,
  );
  assert.match(
    hint({ grid: "manual", changed: true, mode: "scale", corners: 4 }).text,
    /save/,
  );
});

test("Marks in progress stay in the right editor until saved", () => {
  assert.equal(hint({ ...scale, finishPoints: 1 }).action, "finish");
  assert.equal(
    hint({ ...scale, changed: true, finishPoints: 2, lineChanged: true })
      .action,
    "finish",
  );
  assert.equal(
    hint({ ...timed, changed: true, finishPoints: 0, lineChanged: true })
      .action,
    "finish",
  );
  assert.equal(hint({ ...scale, changed: true }).action, "grid");
  assert.equal(hint({ ...timed, mode: "scale" }).action, "track");
  assert.equal(hint({ ...timed, mode: "finish" }).step, "Finish");
});

test("Camera timing, manual selection and running jobs do not require another scan", () => {
  assert.equal(hint({ lineSaved: true, finishPoints: 2 }).step, "Cars");
  assert.doesNotMatch(hint({ ...timed, detector: false }).text, /Find cars/);
  assert.match(hint({ ...timed, cars: 2 }).text, /how much of the video/);
  assert.equal(hint({ mode: "review", tracking: true }).action, undefined);
});

test("Replay guidance reacts to missing scale, finish and laps for the selected car", () => {
  assert.equal(hint({ mode: "review" }).action, "grid");
  assert.equal(hint({ ...scale, mode: "review" }).action, "finish");
  const replay = { ...timed, mode: "review" };
  assert.match(hint(replay).text, /two crossings/);
  assert.equal(hint(replay).action, "finish");
  assert.equal(hint({ ...replay, laps: 2 }).action, undefined);
});
