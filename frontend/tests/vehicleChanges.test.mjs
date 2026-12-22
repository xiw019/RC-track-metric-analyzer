import assert from "node:assert/strict";
import test from "node:test";
import {
  assignments,
  feedbackChanges,
  undoChanges,
  indexLibrary,
} from "../src/live/vehicleChanges.ts";

const stint = (id, changes = {}) => ({
  id,
  vehicle_id: "blue",
  vehicle: 2,
  corrections: [],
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
    { ...a, confirmed: true, review: false, corrections: [{}] },
  ];
  assert.deepEqual(undoChanges(before, after, changes), [
    { stint: "a", previous: 2, revision: 1, target: "blue", undo: true },
  ]);
  assert.deepEqual(undoChanges(before, before, changes), []);
});

test("an identity move can be undone by ID even when rows change order", () => {
  const before = [stint("a"), stint("b")],
    moved = stint("a", {
      vehicle_id: "mint",
      vehicle: 9,
      corrections: [{}, {}],
    });
  assert.deepEqual(
    undoChanges(before, [before[1], moved], assignments(before, "mint")),
    [{ stint: "a", previous: 9, revision: 2, target: "blue", undo: true }],
  );
});

test("lap summary uses the first photo and best lap across every stint for a car", () => {
  const entries = [
    stint("a", { laps: [{ duration: 4 }] }),
    stint("b", { laps: [{ duration: 3 }, { duration: 8 }] }),
    stint("c", { vehicle_id: "red" }),
  ];
  const { groups } = indexLibrary({ entries, identities: [] });
  assert.deepEqual(groups.get("blue"), { photo: "a", laps: 3, best: 3 });
  assert.equal(groups.get("red").laps, 0);
});

test("previous shells keep lap totals without supplying a cover or training photo", () => {
  const old = stint("old", { previous_shell: true, laps: [{ duration: 3 }] });
  const current = stint("new", { can_learn: true, laps: [{ duration: 6 }] });
  const group = (...entries) =>
    indexLibrary({ entries, identities: [] }).groups.get("blue");
  assert.equal(group(old).photo, undefined);
  assert.deepEqual(group(old, current), { photo: "new", laps: 2, best: 3 });
  assert.deepEqual(group(current, old), group(old, current));
  assert.deepEqual(feedbackChanges([old, current], true), feedbackChanges([current], true));
  assert.equal(assignments([old], "red").length, 1);
});
