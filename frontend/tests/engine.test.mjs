import test from "node:test";
import assert from "node:assert/strict";
import {
  analysisControls,
  effectiveEngine,
  enginePreferences,
  saveEnginePreferences,
} from "../src/analysis/engine.ts";

test("Job controls wait together without confusing manual search with automatic recovery", () => {
  const options = { device: "auto", rf_detr: false, bidirectional: false, learn_appearance: true };
  const info = { rf_detr: true, cuda_available: false };
  const settings = { options, info, error: "" };
  const state = (input, limits = "ready") => {
    const { ready, canFind, canRecover } = analysisControls(input, limits);
    return [ready, canFind, canRecover];
  };
  for (const limits of ["draft", "checking"])
    assert.deepEqual(state(settings, limits), [false, false, false]);
  assert.deepEqual(state({ ...settings, info: null }), [false, false, false]);
  assert.deepEqual(state(settings), [true, true, false]);
  assert.deepEqual(state({ ...settings, info: null, error: "Offline" }), [true, false, false]);
  const bidirectional = { ...options, bidirectional: true };
  assert.deepEqual(state({ options: bidirectional, info: null, error: "Offline" }), [true, false, true]);
  assert.deepEqual(state({ ...settings, options: { ...options, rf_detr: true } }), [true, true, true]);
});

test("Saved engine choices survive the new appearance setting", (t) => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  let value = JSON.stringify({ device: "cpu", rf_detr: false, bidirectional: true });
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: () => value,
      setItem: (_, next) => { value = next; },
    },
  });
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, "localStorage", previous);
    else delete globalThis.localStorage;
  });
  const saved = enginePreferences();
  assert.equal(saved.device, "cpu");
  assert.equal(saved.rf_detr, false);
  assert.equal(saved.learn_appearance, true);
  saveEnginePreferences({ ...saved, learn_appearance: false });
  assert.equal(enginePreferences().learn_appearance, false);
  value = "invalid";
  assert.equal(enginePreferences().device, "auto");
});

test("the displayed engine and analysis request fall back without overwriting preferences", () => {
  const options = Object.freeze({
    device: "cuda",
    rf_detr: true,
    bidirectional: true,
    learn_appearance: true,
  });
  const unavailable = { device: "auto", rf_detr: false, bidirectional: true };
  assert.deepEqual(effectiveEngine(options, null), unavailable);
  assert.deepEqual(effectiveEngine(options, { cuda_available: false, rf_detr: false }), unavailable);
  const ready = { cuda_available: true, rf_detr: true };
  assert.deepEqual(effectiveEngine(options, ready), {
    device: "cuda", rf_detr: true, bidirectional: true,
  });
  assert.deepEqual(
    effectiveEngine({ ...options, device: "cpu", rf_detr: false }, ready),
    { device: "cpu", rf_detr: false, bidirectional: true },
  );
});
