import { matchesRevisions } from "../src/vehicleSelection.ts";
import { seconds } from "../src/lapStats.ts";
import assert from "node:assert/strict";
import test from "node:test";
import {
  assignments,
  feedbackChanges,
  undoChanges,
  remainingUndo,
  indexLibrary,
  compareStints,
} from "../src/live/vehicleChanges.ts";

const stint = (id, changes = {}) => ({
  id,
  vehicle_id: "blue",
  vehicle: 2,
  revision: 0,
  reason: "absent",
  review: false,
  laps: [],
  ...changes,
});

test("batch moves skip active and already assigned cars and keep fresh identities explicit", () => {
  const rows = [
    stint("a"),
    stint("b", { reason: null }),
    stint("c", { vehicle_id: "red", vehicle: 1 }),
  ];
  assert.deepEqual(assignments(rows, "blue"), [
    { stint: "c", target: "blue", previous: 1, revision: 0 },
  ]);
  assert.deepEqual(
    assignments(rows, null).map((c) => c.stint),
    ["a", "c"],
  );
  assert.deepEqual(
    assignments(rows.slice(0, 1), "blue", true).map((c) => c.stint),
    ["a"],
  );
});

test("one missing or superseded stint invalidates the whole selection or undo", () => {
  const a = stint("a", { revision: 1 });
  const b = stint("b");
  const expected = [["a", 1], ["b", 0]];
  assert.ok(matchesRevisions([b, a], expected));
  assert.ok(!matchesRevisions([a], expected));
  assert.ok(!matchesRevisions([a, { ...b, revision: 2 }], expected));
});

test("recording revisions distinguish track numbers from Live keys and ignore unselected rows", () => {
  const picked = new Map([[7, 1], [9, 0]]);
  const rows = [{ id: 7, revision: 1 }, { id: 9, revision: 0 }, { id: 1, revision: 2 }];
  assert.ok(matchesRevisions(rows, picked));
  assert.ok(!matchesRevisions([rows[0], { id: "9", revision: 0 }], picked));
  assert.ok(!matchesRevisions([rows[0], { id: 9, revision: 1 }], picked));
  assert.deepEqual([...picked], [[7, 1], [9, 0]]);
});

test("feedback changes only eligible photos and undo follows the saved revision", () => {
  const a = stint("a", { can_learn: true, review: true });
  const b = stint("b", { can_learn: true, confirmed: true });
  const before = [a, b, stint("data")];
  const changes = feedbackChanges(before, true);
  assert.deepEqual(changes, [
    { stint: "a", previous: 2, target: "blue", revision: 0, learn: true },
  ]);
  assert.deepEqual(
    feedbackChanges(before, false).map((c) => c.stint),
    ["b"],
  );
  const after = [
    { ...b, confirmed: false },
    { ...a, confirmed: true, review: false, revision: 1 },
  ];
  assert.deepEqual(undoChanges(before, after, changes), [
    { change: { stint: "a", previous: 2, revision: 1, target: "blue", undo: true }, photoOnly: false },
  ]);
  assert.deepEqual(undoChanges(before, before, changes), []);
  const label = undoChanges([a], [{ ...a, confirmed: true }], changes);
  assert.equal(label[0].photoOnly, true);
});

test("a peer deleting a photo invalidates only the label undo", () => {
  const a = stint("a", { photo: "saved" });
  const b = stint("b", { photo: "saved" });
  const saved = [
    { ...a, confirmed: true, revision: 1 },
    { ...b, vehicle_id: "mint", vehicle: 9, revision: 1 },
  ];
  const changes = [...feedbackChanges([{ ...a, can_learn: true }], true), ...assignments([b], "mint")];
  const undo = undoChanges([a, b], saved, changes);
  assert.equal(undo.length, 2);
  assert.deepEqual(remainingUndo(saved, undo), undo);
  const deleted = saved.map((row) => ({ ...row, photo: "deleted" }));
  assert.deepEqual(remainingUndo(deleted, undo).map((u) => u.change.stint), ["b"]);
  assert.deepEqual(remainingUndo([saved[0]], undo), []);
  assert.deepEqual(remainingUndo([saved[0], { ...saved[1], revision: 2 }], undo), []);
});

test("an identity move can be undone by ID even when rows change order", () => {
  const before = [stint("a"), stint("b")],
    moved = stint("a", {
      vehicle_id: "mint",
      vehicle: 9,
      revision: 2,
    });
  assert.deepEqual(
    undoChanges(before, [before[1], moved], assignments(before, "mint")),
    [{ change: { stint: "a", previous: 9, revision: 2, target: "blue", undo: true }, photoOnly: false }],
  );
});

test("lap summary uses the first photo and best lap across every stint for a car", () => {
  const entries = [
    stint("a", { photo: "video", laps: [{ duration: 4 }] }),
    stint("b", { photo: "video", laps: [{ duration: 3 }, { duration: 8 }] }),
    stint("c", { vehicle_id: "red" }),
  ];
  const { groups } = indexLibrary({ entries, identities: [] });
  assert.deepEqual(groups.get("blue"), { cover: entries[0], laps: 3, best: 3 });
  assert.equal(groups.get("red").laps, 0);
});

test("previous shells keep lap totals without supplying a cover or training photo", () => {
  const old = stint("old", { photo: "saved", previous_shell: true, laps: [{ duration: 3 }] });
  const current = stint("new", { photo: "video", can_learn: true, laps: [{ duration: 6 }] });
  const group = (...entries) =>
    indexLibrary({ entries, identities: [] }).groups.get("blue");
  assert.equal(group(old).cover, undefined);
  assert.deepEqual(group(old, current), { cover: current, laps: 2, best: 3 });
  assert.deepEqual(group(current, old), group(old, current));
  assert.deepEqual(feedbackChanges([old, current], true), feedbackChanges([current], true));
  assert.equal(assignments([old], "red").length, 1);
});

test("a deleted photo cannot become the cover or erase laps", () => {
  const deleted = stint("deleted", { photo: "deleted", laps: [{ duration: 5 }] });
  const preview = stint("preview", { photo: "video" });
  const first = stint("first", { photo: "saved" });
  const last = stint("last", { photo: "saved" });
  const group = (...entries) => indexLibrary({ entries, identities: [] }).groups.get("blue");
  assert.deepEqual(group(deleted), { laps: 1, best: 5, cover: undefined });
  assert.equal(group(deleted, preview).cover, preview);
  assert.equal(group(preview, deleted, first, last).cover, first);
  assert.equal(assignments([deleted], "red").length, 1);
});

test("a stint without a photo candidate keeps its laps and cannot mask a video cover", () => {
  const absent = stint("absent", { laps: [{ duration: 3 }] });
  const video = stint("video", { photo: "video" });
  const group = (...entries) => indexLibrary({ entries, identities: [] }).groups.get("blue");
  assert.deepEqual(group(absent), { laps: 1, best: 3, cover: undefined });
  assert.equal(group(absent, video).cover, video);
});

test("corrected cars keep original Stint ordinals and weight each lap equally", () => {
  const rows = [
    stint("a", { run: "morning", previous_shell:true, laps: [{duration:3}, {duration:5}] }),
    stint("b", {run:"morning", vehicle_id:"red", review:true}),
    stint("c", {run:"afternoon", reason:"track_lost", laps:[{duration:10}]}),
  ];
  const [blue,red] = compareStints(rows);
  assert.deepEqual([blue.laps,blue.best,blue.average],[3,3,6]);
  assert.equal(red.average,null);
  assert.deepEqual(compareStints(rows,"",true).map(c=>c.id),["red","blue"]);
  const [late]=compareStints(rows,"afternoon",true);
  assert.equal(late.stints[0].ordinal,3);
  assert.equal(late.average,10);
  const corrected=rows.map(row=>row.id==="c"?{...row,vehicle_id:"red"}:row);
  assert.deepEqual(compareStints(corrected).map(c=>c.laps),[2,1]);
  assert.deepEqual(compareStints(rows).map(c=>c.laps),[3,0]);
});

test("Live and recorded clocks share precision and missing-time display", () => {
  assert.equal(seconds(0), "0.000");
  assert.equal(seconds(12.3458), "12.346");
  assert.equal(seconds(12.3458, 1), "12.3");
  assert.equal(seconds(12.3458, 0), "12");
  for (const missing of [undefined, null, NaN, Infinity]) assert.equal(seconds(missing), "—");
});
