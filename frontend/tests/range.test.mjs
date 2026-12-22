import assert from "node:assert/strict";
import test from "node:test";
import { durationEnd, rangeDetails, validRange } from "../src/analysis/range.ts";

const video = { frames: 3600, fps: 20, duration: 180 };
const clip = { ...video, source_start: 1000, source_end: 2800 };

test("a short Run inside a long recording starts on its entire clip", () => {
  const short = { ...clip, source_end: 1199 };
  const range = rangeDetails(short, { start: 1000, end: 1199 });
  assert.equal(range.clipped, true);
  assert.equal(range.kind, "whole");
  assert.equal(range.firstEnd, undefined);
  assert.equal(durationEnd(short, 1180, 30), 1199);
});

test("the first 30 seconds use absolute source frames and include both ends", () => {
  const first = rangeDetails(clip, { start: 1000, end: 1599 });
  assert.deepEqual(first, {
    first: 1000, last: 2800, clipped: true, kind: "first", firstEnd: 1599,
  });
  assert.equal(rangeDetails(clip, { start: 1001, end: 1600 }).kind, "part");
  assert.equal(durationEnd(clip, 1001, 30), 1600);
});

test("first 30 seconds is offered only beyond 40 seconds of linked footage", () => {
  const exact = { ...clip, source_end: 1799 };
  const range = { start: 1000, end: 1599 };
  assert.equal(rangeDetails(exact, range).firstEnd, undefined);
  assert.equal(rangeDetails(exact, range).kind, "part");
  assert.equal(rangeDetails({ ...exact, source_end: 1800 }, range).firstEnd, 1599);
});

test("full recordings keep frame zero and round fractional frame rates once", () => {
  const whole = rangeDetails(video, { start: 0, end: 3599 });
  assert.equal(whole.clipped, false);
  assert.equal(whole.kind, "whole");
  assert.equal(whole.firstEnd, 599);
  assert.equal(durationEnd({ ...video, fps: 29.97 }, 100, 30), 998);
});

test("a single clip bound still limits the selection and duration presets", () => {
  const head = { ...video, source_end: 399 };
  const tail = { ...video, source_start: 1000 };
  assert.equal(rangeDetails(head, { start: 0, end: 399 }).kind, "whole");
  assert.equal(rangeDetails(tail, { start: 1000, end: 3599 }).kind, "whole");
  assert.equal(validRange(head, 0, 400), false);
  assert.equal(validRange(tail, 999, 3599), false);
  assert.equal(durationEnd(head, 350, 10), 399);
  assert.equal(durationEnd(tail, 999, 10), undefined);
});

test("an analysis interval requires two or more whole frames inside the source", () => {
  assert.equal(validRange(clip, 1000, 2800), true);
  assert.equal(validRange(clip, 2799, 2800), true);
  for (const [start, end] of [
    [999, 1001], [2799, 2801], [1000, 1000], [1001, 1000],
    [1000.5, 1002], [1000, 1002.5], [NaN, 2800],
  ]) {
    assert.equal(validRange(clip, start, end), false, `F${start} to F${end}`);
  }
});

test("a duration preset stops at the last frame or declines an unusable start", () => {
  assert.equal(durationEnd(clip, 2799, 60), 2800);
  for (const frame of [999, 2800, 2801]) {
    assert.equal(durationEnd(clip, frame, 10), undefined);
  }
  const single = { ...clip, source_end: 1000 };
  assert.equal(durationEnd(single, 1000, 10), undefined);
  assert.equal(validRange(single, 1000, 1000), false);
});
