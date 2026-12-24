import assert from "node:assert/strict";
import test from "node:test";
import { validateVideo, videoAccept } from "../src/library/videoUpload.ts";

test("the video picker and the upload path accept the same recording types", () => {
  const types = [".mp4", ".mov", ".avi", ".webm", ".mkv"];
  assert.deepEqual(videoAccept.split(","), types);
  for (const extension of types)
    validateVideo({ name: "heat.1" + extension.toUpperCase(), size: 1 });
  for (const name of ["track", "clip.avi.jpg", "mp4", "lap.mp4 "])
    assert.throws(() => validateVideo({ name, size: 1 }), /MP4/);
});

test("reject empty or oversized recordings before any upload", () => {
  const limit = 512 * 1024 ** 2;
  validateVideo({ name: "lap.mp4", size: limit });
  for (const size of [0, limit + 1])
    assert.throws(() => validateVideo({ name: "lap.mp4", size }), /512 MB/);
});
