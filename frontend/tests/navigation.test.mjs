import assert from "node:assert/strict";
import test from "node:test";
import { initialNavigation, navigate } from "../src/flow/navigation.ts";

test("recordings open in analysis unless importing or tracking", () => {
  const video = {};
  assert.deepEqual(initialNavigation({ video }), {
    surface: "analysis",
    mode: "scale",
  });
  assert.deepEqual(initialNavigation({ video, fresh: true }), {
    surface: "editor",
    mode: "scale",
  });
  assert.deepEqual(
    initialNavigation({ video: { calibration: { points: [{}] } }, job: {} }),
    { surface: "editor", mode: "select" },
  );
  assert.deepEqual(initialNavigation({ video, result: {} }), {
    surface: "analysis",
    mode: "review",
  });
  assert.equal(
    initialNavigation({ video, result: {}, draft: { mode: "finish" } }).mode,
    "finish",
  );
});
test("moving between sessions and analysis preserves the editor step", () => {
  const editing = { surface: "editor", mode: "finish" };
  const restored = navigate(navigate(editing, { surface: "library" }), {
    surface: "analysis",
  });
  assert.deepEqual(restored, { surface: "analysis", mode: "finish" });
  assert.deepEqual(navigate(restored, { mode: "review" }), {
    surface: "analysis",
    mode: "review",
  });
  assert.equal(editing.surface, "editor");
});
