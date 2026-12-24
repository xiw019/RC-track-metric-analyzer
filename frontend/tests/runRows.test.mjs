import assert from "node:assert/strict";
import test from "node:test";
import { recordingSession } from "../src/analysis/workbench/session.ts";
import {
  currentLaps,
  recordedRows,
  recordedTrace,
  timingRows,
} from "../src/analysis/workbench/runRows.ts";

test("A data-only Run groups Stints by vehicle and keeps each passage address", () => {
  const base = "/practice/session/runs/morning";
  const summary = {
    entries: [
      { id: "first", vehicle: 5, name: "White" },
      { id: "other", vehicle: 9, name: "White" },
      { id: "return", vehicle: 5, name: "White" },
    ],
    laps: [
      { stint: "first", number: 1, duration: 8.25, cursor: 10 },
      { stint: "other", number: 1, duration: 7, cursor: 15 },
      { stint: "other", number: 2, duration: 8, cursor: 17 },
      { stint: "return", number: 1, duration: 9, cursor: 31 },
    ],
    more: false,
  };
  const [white, other] = timingRows(base, summary);
  assert.deepEqual(white.laps.map((l) => [l.id, l.number, l.duration]), [
    ["first/1", 1, 8.25],
    ["return/1", 2, 9],
  ]);
  assert.equal(other.laps[0].car, 9);
  const last = white.laps[1];
  assert.equal(last.stint, "return");
  assert.equal(last.path, base + "/laps/return/1");
  assert.equal("replay" in last, false);

  summary.entries[2].vehicle = 9;
  const [before, after] = timingRows(base, summary);
  assert.equal(before.laps.length, 1);
  assert.deepEqual(after.laps[2], { ...last, car: 9, number: 3 });
  assert.deepEqual(currentLaps([before, after], [last, white.laps[0]]), [
    after.laps[2], before.laps[0],
  ]);
  assert.deepEqual(currentLaps([before], [last]), [last]);
  assert.equal(last.car, 5);
});

test("A live delta preserves completed laps and copies only cars with new passages", () => {
  const base = "/practice/session/runs/afternoon";
  const entries = [
    { id: "a", vehicle: 5, name: "Green" },
    { id: "b", vehicle: 9, name: "Blue" },
    { id: "c", vehicle: 5, name: "Green" },
  ];
  const laps = [
    { stint: "a", number: 1, duration: 8, cursor: 10 },
    { stint: "b", number: 1, duration: 9, cursor: 12 },
    { stint: "a", number: 2, duration: 7, cursor: 15 },
    { stint: "c", number: 1, duration: 6, cursor: 17 },
  ];
  const prior = timingRows(base, { entries, laps: laps.slice(0, 2) });
  const delta = { entries, laps: laps.slice(2) };
  const next = timingRows(base, delta, prior);
  assert.deepEqual(next, timingRows(base, { entries, laps }));
  assert.notEqual(next[0], prior[0]);
  assert.equal(next[0].laps[0], prior[0].laps[0]);
  assert.equal(next[1], prior[1]);
  assert.equal(prior[0].laps.length, 1);
  assert.deepEqual(timingRows(base, delta, prior), next);

  // A different roster replays the entire journal, including old passages.
  const merged = entries.map((entry) => ({ ...entry, vehicle: 9, name: "Mint" }));
  const rebuilt = timingRows(base, { entries: merged, laps });
  assert.equal(rebuilt.length, 1);
  assert.equal(rebuilt[0].label, "Mint");
  const [selected] = currentLaps(rebuilt, [next[0].laps[2]]);
  assert.equal(selected, rebuilt[0].laps[3]);
  assert.equal(selected.label, "Mint");
  assert.equal(selected.car, 9);
  assert.equal(next[0].laps[2].label, "Green");
});

test("Recording laps stay with their linked view, local car and fractional clock", () => {
  for (const [id, x] of [["front", 80], ["side", 12]]) {
    const car = { id: 5, name: "White", laps: [], samples: [], stats: {} };
    const second = {
      ...car,
      id: 9,
      laps: [{
        lap_number: 3, start_time: 1.125, end_time: 2.375,
        start_frame: 4, end_frame: 10, lap_time: 1.25, estimated: true,
      }],
      samples: [4, 5, 6, 7, 9, 10].map((frame) => ({
        frame, observed: frame !== 7, x, y: frame, speed: 11,
      })),
    };
    const replay = recordingSession(
      { id, name: "Race.mp4", fps: 4, frames: 12, width: 160, height: 90 },
      { cars: [car, second] },
    );
    const [empty, row] = recordedRows(replay);
    assert.deepEqual(empty.laps, []);
    const [lap] = row.laps;
    assert.equal(lap.replay, replay);
    assert.equal("path" in lap, false);
    assert.deepEqual([lap.car, lap.number, lap.duration, lap.estimated], [9, 3, 1.25, true]);
    const reordered = { ...replay, cars: [...replay.cars].reverse() };
    assert.equal(recordedRows(reordered)[0].laps[0].id, lap.id);
    assert.deepEqual(recordedTrace({ ...lap, replay: reordered }), recordedTrace(lap));
    assert.notEqual(recordedRows({ ...reordered, revision: "new" })[0].laps[0].id, lap.id);
    assert.deepEqual(recordedTrace(lap), {
      view: id, width: 160, height: 90,
      points: [
        [0.125, 11, x, 5, true],
        [0.375, 11, x, 6, false],
        [1.125, 11, x, 9, true],
      ],
    });
  }
});

test("A confirmed vehicle joins fragments by time without changing lap or trace identity", () => {
  const track = (id, start) => ({ id, name: "Observed " + id, samples: [], stats: {},
    laps: [{ lap_number: 1, start_frame: start, end_frame: start + 3, lap_time: 3 }] });
  const replay = recordingSession({ id: "side", name: "Test", fps: 1, frames: 30 },
    { cars: [track(5, 10), track(9, 1)] }, "analysis:alias");
  const original = recordedRows(replay);
  const car = { id: "vehicle", name: "Copper", number: 3 };
  const numbered = recordedRows(replay, new Map([[5, { ...car, name: "" }]]));
  assert.equal(numbered[0].label, 3);
  assert.equal(numbered[0].laps[0].label, 3);
  assert.equal(numbered[1].label, "Observed 9");
  const joined = recordedRows(replay, new Map([[5, car], [9, car]]));
  assert.equal(joined.length, 1);
  assert.equal(joined[0].label, "Copper");
  assert.deepEqual(joined[0].laps.map((l) => [l.number, l.car, l.duration]), [[1, 9, 3], [2, 5, 3]]);
  const first = original[0].laps[0];
  assert.equal(currentLaps(joined, [first])[0], joined[0].laps[1]);
  assert.equal(currentLaps(original, [joined[0].laps[1]])[0], first);
  assert.equal(first.number, 1);
  assert.equal(first.id, "side/analysis/5/1");
});

test("Long laps preserve the downsampling phase and resume immediately after gaps", () => {
  const first = 642001, last = first + 1800;
  const samples = [0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 1799, 1800].map((offset) => ({
    frame: first + offset, x: offset, y: 0, speed: 1, observed: offset !== 10,
  }));
  const replay = recordingSession(
    { id: "late", name: "Final", fps: 1, frames: 648000 },
    { cars: [{ id: 5, name: "Green", samples, stats: {}, laps: [
      { lap_number: 1, start_frame: first, end_frame: last, lap_time: last - first },
    ] }] },
  );
  const trace = recordedTrace(recordedRows(replay)[0].laps[0]);
  assert.deepEqual(trace.points.map(([time, , , , gap]) => [time, gap]), [
    [0, true], [3, false], [8, true], [9, false], [11, true], [12, false],
    [1799, true], [1800, false],
  ]);
});
