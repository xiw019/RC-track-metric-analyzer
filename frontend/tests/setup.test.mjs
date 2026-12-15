import test from "node:test";
import assert from "node:assert/strict";
import { cropForCar, selectionTarget } from "../src/analysis/selection.ts";
import { captureDraft, restoreDraft } from "../src/library/drafts.ts";

const green = { id: 1, name: "Green", bbox: [20, 20, 20, 10] };
const red = { id: 2, name: "Red", bbox: [96, 70, 18, 12] };
const video = { id: "practice", width: 128, height: 90, frames: 300 };
const cal = { points: [], finish: [], width: 0.5, height: 0.5 };
const initial = {
  cars: [],
  active: 0,
  start: 0,
  end: 299,
  correcting: false,
  tiles: true,
  mode: "select",
  returnTo: "select",
  cal,
};

test("Distinct detections append while a repeat focuses the original car", () => {
  assert.equal(selectionTarget([green], 1, red.bbox), undefined);
  assert.equal(selectionTarget([green, red], 2, green.bbox), green);
  assert.equal(selectionTarget([green, red], 1, [93, 67, 24, 18]), red);
  assert.equal(selectionTarget([green, red], 1), green);
  assert.equal(selectionTarget([green, red], 0), undefined);
});

test("Car thumbnails stay within the frame even at a corner", () => {
  for (const box of [
    [0, 0, 40, 12],
    [120, 72, 8, 18],
    [0, 0, 128, 90],
  ]) {
    const [x, y, w, h] = cropForCar(box, 128, 90).split(" ").map(Number);
    assert.ok(x >= 0 && x + w <= 128 && y >= 0 && y + h <= 90);
    assert.equal(w, 2 * h);
    assert.ok(x <= box[0] + box[2] / 2 && x + w >= box[0] + box[2] / 2);
    assert.ok(y <= box[1] + box[3] / 2 && y + h >= box[1] + box[3] / 2);
  }
});

test("An untouched setup and a completed analysis need no draft", () => {
  assert.equal(captureDraft(video, null, cal, initial), undefined);
  const result = {
    start_frame: 60,
    end_frame: 90,
    cars: [{ ...green, samples: [{}] }],
  };
  const setup = { ...initial, start: 60, end: 90, cars: [green], active: 1 };
  assert.equal(captureDraft(video, result, cal, setup), undefined);
  const draft = captureDraft(video, result, cal, { ...setup, end: 110 });
  assert.equal(restoreDraft(draft, video, result, cal).frame, 60);
  assert.equal(JSON.stringify(draft).includes("samples"), false);
  assert.equal(
    restoreDraft(draft, video, { ...result, cars: [red] }, cal),
    undefined,
  );
});

test("Unfinished timing and car inputs belong to one recording and scale", () => {
  const pending = { ...cal, finish: [[50, 30]], finish_reference: 0 };
  const setup = {
    ...initial,
    mode: "finish",
    cal: pending,
    cars: [green, red],
    active: 2,
    start: 54,
  };
  const draft = captureDraft(video, null, cal, setup);
  const restored = restoreDraft(draft, video, null, cal);
  assert.equal(restored.frame, 0);
  assert.equal(restored.start, 54);
  assert.deepEqual(restored.cars, [green, red]);
  assert.equal(restored.active, 2);
  assert.deepEqual(restored.cal.finish, pending.finish);
  assert.equal(
    restoreDraft(draft, { ...video, id: "other" }, null, cal),
    undefined,
  );
  assert.equal(
    restoreDraft(draft, video, null, { ...cal, width: 3 }),
    undefined,
  );
  assert.equal(
    restoreDraft(draft, { ...video, lens: { rms: 1 } }, null, cal),
    undefined,
  );
});
