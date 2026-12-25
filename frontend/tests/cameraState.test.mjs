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
  setupHint,
  linePending,
  awaitsDetection,
  trackState,
} from "../src/live/cameraState.ts";

const live = { state: "live", cars: [], area: [], finish: [] };

test("only fresh automatic timing can report cars awaiting identity", () => {
  const all = { ...live, automatic: true, tracking: true, finish: [[1, 2], [3, 4]] };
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
  const setup = { ...live, automatic: true, track: { state: "ready" } };
  assert.equal(cameraHint(setup), "");
  assert.equal(
    cameraHint(setup, "finish"),
    "Click both ends of the finish line.",
  );
  assert.equal(emptyBoard(setup), "");
  assert.equal(
    setupHint(setup),
    "Grid found. Mark the track area in the camera picture.",
  );
  assert.equal(
    setupHint({ ...setup, area: [[1, 2]], finish: [[2, 3]] }),
    "Check the marks, then find cars.",
  );
});

test("timing without a drawn line says how the finish line is found", () => {
  const all = { ...live, automatic: true, run_id: "one", scope: "all", tracking: true };
  assert.equal(cameraHint(all), "Choosing a finish line…");
  const chosen = { ...all, finish: [[1, 2], [3, 4]], finish_default: true };
  assert.equal(cameraHint(chosen), "Finish line chosen automatically.");
  assert.equal(linePending(chosen), true);
  // The driver's own line needs no message and stays locked while timing runs.
  const drawn = { ...chosen, finish_default: false };
  assert.equal(cameraHint(drawn), "");
  assert.equal(linePending(drawn), false);
  assert.equal(linePending({ ...live, tracking: false }), false);
});

test("a manual capture only previews and records", () => {
  assert.equal(
    emptyBoard({ ...live, preview_id: "x" }),
    "Preview only. Start recording to save a run.",
  );
  assert.equal(emptyBoard(live), "");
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

test("automatic timing scans a bare view once and reports one track state", () => {
  const bare = { ...live, automatic: true, tracking: false };
  assert.equal(awaitsDetection(bare), true);
  assert.equal(trackState(bare), "recognizing");
  // A manual capture, a result, drawn marks or running timing never start a scan.
  for (const override of [
    { automatic: false },
    { track: { state: "missing" } },
    { track: { state: "lost" } },
    { track: { state: "ready" } },
    { area: [[0, 0], [9, 0], [9, 9]] },
    { finish: [[0, 0], [9, 9]] },
    { tracking: true },
  ])
    assert.equal(awaitsDetection({ ...bare, ...override }), false);
  assert.equal(trackState({ ...bare, track: { state: "scanning" } }), "recognizing");
  assert.equal(trackState({ ...bare, track: { state: "ready" } }), "recognized");
  for (const state of ["missing", "lost"])
    assert.equal(trackState({ ...bare, track: { state } }), "missing");
  // Timing on hand-drawn marks stays limited until a track is recognized.
  assert.equal(trackState({ ...bare, tracking: true, finish: [[0, 0], [9, 9]] }), "missing");
});
