import test from "node:test";
import assert from "node:assert/strict";
import { trackingRequest } from "../src/analysis/trackingRequest.ts";
import { checkedJob } from "../src/analysis/trackingJob.ts";
import {
  selectionHint,
  followLabel,
  maxCars,
} from "../src/analysis/selection.ts";

const car = { id: 5, name: "Car 05", bbox: [3, 5, 30, 20] };
const second = { ...car, id: 6, name: "Car 06", bbox: [100, 5, 30, 20] };
const analysis = { device: "cpu", bidirectional: true, rf_detr: false };
const setup = {
  analysis,
  result: {
    start_frame: 10,
    cars: [
      { ...car, laps: [1, 2] },
      { ...second, samples: [5] },
    ],
  },
  cars: [car],
  start: 70,
  end: 230,
  savedEnd: 250,
  correcting: false,
  learnAppearance: true,
};

test("a job stays on the submitted Run source through every status", () => {
  const job = { id: "job-1", video_id: "clip-a", status: "queued" };
  assert.equal(checkedJob(job, "clip-a"), job);
  for (const invalid of [null, { ...job, id: "" }, { ...job, id: "x/cancel" }, { ...job, video_id: "clip-b" }])
    assert.throws(() => checkedJob(invalid, "clip-a"), /does not match/);
  for (const status of ["queued", "running", "done", "cancelled", "error"]) {
    const update = { ...job, status };
    assert.equal(checkedJob(update, "clip-a", job.id), update);
    assert.throws(() => checkedJob(update, "clip-b", job.id), /does not match/);
    assert.throws(() => checkedJob(update, "clip-a", "job-2"), /does not match/);
  }
});

test("recovery posts engine settings alone and leaves the saved range intact", () => {
  assert.deepEqual(trackingRequest("recover", { ...setup, correcting: true }), {
    path: "/recover",
    body: analysis,
  });
});

test("retry uses saved boxes and the original range without a correction prefix", () => {
  const request = trackingRequest("retry", { ...setup, correcting: true });
  assert.equal(request.path, "/track");
  assert.deepEqual(request.body, {
    ...analysis,
    frame: 10,
    end_frame: 250,
    cars: [car, second],
    learn_appearance: true,
    keep_prefix: false,
  });
  assert.match(
    request.confirmation,
    /Track 2 cars from F10 through F250 using the saved boxes/,
  );
});

test("only a replay correction keeps earlier samples and a single car skips learning", () => {
  const fixed = trackingRequest("track", {
    ...setup, end: 250, correcting: true,
    result: { start_frame: 10, cars: [car] },
    cars: [{ ...car, reportId: car.id }],
  });
  assert.deepEqual(fixed.body.cars, [car]);
  assert.equal(fixed.body.keep_prefix, true);
  assert.equal(fixed.body.learn_appearance, false);
  assert.match(fixed.confirmation, /^Resume from F70 through F250/);
  const fresh = trackingRequest("track", { ...setup, result: null });
  assert.equal(fresh.confirmation, undefined);
  assert.equal(fresh.body.keep_prefix, false);
  const replaced = trackingRequest("track", setup);
  assert.equal(replaced.body.keep_prefix, false);
  assert.match(
    replaced.confirmation,
    /Track 1 car from F70 through F230 using your selection/,
  );
});

test("multi-car selection respects the appearance preference", () => {
  const options = { ...setup, cars: [car, second] };
  assert.equal(trackingRequest("track", options).body.learn_appearance, true);
  assert.equal(
    trackingRequest("track", { ...options, learnAppearance: false }).body
      .learn_appearance,
    false,
  );
});

test("a full selection never suggests the disabled add action but still allows redraw", () => {
  const full = {
    count: maxCars,
    awayFromStart: true,
    finding: false,
    drawing: false,
  };
  assert.match(selectionHint(full), /Remove one/);
  assert.match(selectionHint({ ...full, finding: true }), /Remove one/);
  assert.match(
    selectionHint({ ...full, drawing: true, redraw: car.name }),
    /around Car 05/,
  );
  assert.match(selectionHint({ ...full, count: 1 }), /Add manually/);
  assert.match(selectionHint({ ...full, count: 0 }), /^Click a car/);
  assert.match(
    selectionHint({ ...full, count: 1, finding: true }),
    /Looking for cars/,
  );
});

test("the follow action distinguishes a correction from a new selection", () => {
  assert.equal(followLabel(0, 70, false), "Pick a car to follow");
  assert.equal(followLabel(1, 70, false), "Follow 1 car");
  assert.equal(followLabel(2, 70, false), "Follow 2 cars");
  assert.equal(followLabel(1, 70, true), "Resume from F70");
});
