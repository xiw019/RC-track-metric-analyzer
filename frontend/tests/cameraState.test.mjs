import test from "node:test";
import assert from "node:assert/strict";
import {
  cameraHint,
  frameWarning,
  identifyingCount,
  freeSpace,
  cameraLabel,
  isPreview,
  emptyBoard,
  pickCar,
  selectedBox,
  setupHint,
} from "../src/live/cameraState.ts";

const live = { state: "live", cars: [], area: [], finish: [] };

test("only fresh automatic timing can report cars awaiting identity", () => {
  const all = { ...live, automatic: true, tracking: true };
  const active = { ...all, identifying: 2, delay: 1 };
  assert.equal(identifyingCount(all), 0);
  assert.equal(emptyBoard(all), "Waiting for cars…");
  assert.equal(identifyingCount(active), 2);
  assert.equal(emptyBoard(active), "");
  assert.equal(cameraHint({ ...active, run_id: "one", scope: "all" }), "");
  for (const override of [
    { state: "waiting" },
    { automatic: false },
    { tracking: false },
    { delay: 1.01 },
    { selected_only: true },
    { retrying_camera: true },
    { timing_failed: true },
  ]) {
    assert.equal(identifyingCount({ ...active, ...override }), 0);
  }
});

test("explicit modes take precedence over automatic guidance and a saved map", () => {
  const preview = { ...live, preview_id: "x", track: { state: "ready" } };
  assert.equal(cameraHint(preview), "");
  assert.equal(
    cameraHint(preview, "finish"),
    "Click both ends of the finish line.",
  );
  assert.equal(emptyBoard(preview), "");
  assert.equal(
    setupHint(preview),
    "Grid found. Mark the track area in the camera picture.",
  );
  assert.equal(
    setupHint({ ...preview, area: [[1, 2]], finish: [[2, 3]] }),
    "Start recording when ready.",
  );
});

test("camera labels distinguish setup, recording, selected timing and disconnection", () => {
  assert.equal(cameraLabel(live), "Recording video");
  assert.equal(
    cameraLabel({ ...live, state: "waiting" }),
    "Waiting for the phone",
  );
  assert.equal(
    cameraLabel({ ...live, state: "waiting", device: "USB", error: "lost" }),
    "Camera stopped",
  );
  const all = { ...live, automatic: true, tracking: true };
  assert.equal(cameraLabel(all), "Finding cars");
  assert.equal(cameraLabel({ ...all, cars: [{}] }), "Timing");
  const selected = { ...live, automatic: true, selected_only: true };
  assert.equal(isPreview(selected), true);
  assert.equal(cameraLabel(selected), "Live preview");
  assert.equal(cameraLabel({ ...selected, tracking: true }), "Finding cars");
  assert.equal(
    cameraLabel({ ...selected, tracking: true, cars: [{}] }),
    "Timing",
  );
});

test("preview readiness and local retries have distinct camera labels", () => {
  const preview = { ...live, device: "USB", preview_id: "new" };
  assert.equal(cameraLabel(preview, false), "Opening camera…");
  assert.equal(cameraLabel(preview, true), "Live preview");
  const retry = {
    ...preview,
    state: "waiting",
    error: "lost",
    retrying_camera: true,
  };
  assert.equal(cameraLabel(retry), "Reconnecting camera…");
  assert.equal(
    cameraLabel({ ...retry, automatic: true, preview_id: undefined }),
    "Reconnecting camera…",
  );
});

test("manual selection resumes a number only on request and never reuses a name as a key", () => {
  const cars = [
    { id: 1, name: "White" },
    { id: 2, name: "White" },
  ];
  const box = [3, 5, 30, 20];
  const fresh = pickCar(box, cars, []);
  assert.equal(fresh.id, 3);
  assert.equal(pickCar(box, cars, [fresh]).id, 4);
  assert.deepEqual(pickCar(box, cars, [fresh], 2), {
    id: 2,
    name: "White",
    bbox: box,
  });
  assert.equal(
    pickCar(
      box,
      Array.from({ length: 99 }, (_, i) => ({ id: i + 1 })),
      [],
    ).id,
    0,
  );
});

test("manual drag normalizes endpoints and clicks choose the nearest visible body", () => {
  const boxes = [
    [0, 0, 10, 10],
    [10, 0, 10, 10],
  ];
  assert.deepEqual(selectedBox([20, 40], [2, 5], boxes), [2, 5, 18, 35]);
  assert.equal(selectedBox([14, 4], [14, 4], boxes), boxes[1]);
  assert.equal(selectedBox([10, 5], [10, 5], boxes), boxes[0]);
  assert.equal(selectedBox([250, 40], [250, 40], boxes), undefined);
});

test("delayed frames take precedence over low rate and clear on disconnect", () => {
  const slow = { ...live, processed_fps: 9, delay: 1 };
  assert.match(frameWarning(slow), /Low frame rate/);
  assert.equal(frameWarning({ ...slow, processed_fps: 10 }), "");
  assert.equal(frameWarning({ ...slow, delay: 1.1 }), "Camera frames delayed");
  assert.equal(frameWarning({ ...slow, state: "waiting" }), "");
  assert.equal(frameWarning({ ...slow, retrying_camera: true }), "");
});

test("disk budget distinguishes zero, unknown, and small positive values", () => {
  assert.equal(freeSpace(null), "Unknown");
  assert.equal(freeSpace(0), "0 B");
  assert.equal(freeSpace(4096), "<1 MB");
  assert.equal(freeSpace(12500000), "12 MB");
  assert.equal(freeSpace(3120000000), "3.1 GB");
});
