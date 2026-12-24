import test from "node:test";
import assert from "node:assert/strict";
import { carSelection, editCars, reportBoxes } from "../src/analysis/carSelection.ts";
import { placeCar } from "../src/analysis/selection.ts";
import { canResume } from "../src/analysis/trackingRequest.ts";

const first = { id: 1, name: "Car 01", bbox: [1, 2, 15, 10] };
const second = { id: 2, name: "Car 02", bbox: [40, 2, 15, 10] };
const result = { start_frame: 10, cars: [{ ...first, samples: [{}], laps: [{}] }] };
const linked = reportBoxes(result);
const correction = { result, start: 20, end: 60, savedEnd: 60, correcting: true, cars: linked };

test("restoring boxes ends a redraw and drops samples and stale selections", () => {
  assert.deepEqual(linked, [{ ...first, reportId: first.id }]);
  const state = carSelection([...linked, second], 2);
  const drawing = editCars(state, { type: "begin", id: 2, frame: 20 });
  assert.equal(editCars(drawing, { type: "begin", frame: 20, id: 3 }), drawing);
  assert.deepEqual(editCars(drawing, { type: "cancel" }), state);
  const restored = editCars(drawing, { type: "replace", cars: linked, active: 2 });
  assert.deepEqual(restored, carSelection(linked, 1));
  assert.deepEqual(editCars(drawing, { type: "remove", id: 2 }), restored);
  assert.deepEqual(editCars(restored, { type: "remove", id: 1 }), carSelection());
});

test("report renames propagate only to boxes still using the saved name and link", () => {
  const rename = { type: "rename", id: 1, previous: first.name, name: "Ruby" };
  const untouched = carSelection(linked);
  assert.equal(editCars(untouched, rename).cars[0].name, "Ruby");
  const pending = editCars(untouched, { type: "rename", id: 1, name: "Mint" });
  for (const state of [pending, carSelection([first]), carSelection()])
    assert.equal(editCars(state, rename), state);
});

test("a redraw keeps the correction link while reusing the slot does not", () => {
  const seeded = placeCar([], first.bbox, undefined, first);
  const redrawn = placeCar(seeded.cars, [3, 2, 15, 10], 1);
  const added = placeCar(redrawn.cars, second.bbox);
  const without = (id) => editCars(carSelection(added.cars), { type: "remove", id }).cars;
  assert.ok(canResume({ ...correction, cars: without(2) }));
  assert.equal(canResume({ ...correction, cars: without(1) }), false);
  const reused = placeCar(without(1), first.bbox);
  assert.deepEqual(reused.cars[0], first);
  assert.equal(canResume({ ...correction, cars: [reused.cars[0]] }), false);
});

test("only one matching report car and an interior frame can keep the prefix", () => {
  assert.ok(canResume(correction));
  for (const change of [
    { correcting: false }, { result: null }, { cars: [] }, { cars: [...linked, second] },
    { result: { ...result, cars: [first, second] } }, { cars: [{ ...second, reportId: 1 }] },
    { cars: [{ ...first, reportId: 2 }] }, { start: 9 }, { start: 10 }, { start: 60 },
    { end: 59 }, { end: 61 },
  ]) assert.equal(canResume({ ...correction, ...change }), false);
});
