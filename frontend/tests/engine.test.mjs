import test from "node:test";
import assert from "node:assert/strict";
import {
  appearanceSummary,
  enginePreferences,
  saveEnginePreferences,
} from "../src/analysis/engine.ts";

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

test("Replay distinguishes a trained model from returns and older results", () => {
  assert.equal(appearanceSummary(undefined), undefined);
  assert.equal(appearanceSummary({ reid: { reidentified: 8 } }), undefined);
  const active = { appearance_status: "active" };
  assert.equal(appearanceSummary({ ...active, appearance_returns: 0 }), "Active");
  assert.equal(appearanceSummary({ ...active, appearance_returns: 1 }), "Active · 1 return");
  assert.equal(appearanceSummary({ ...active, appearance_returns: 2 }), "Active · 2 returns");
  for (const status of ["short", "off", "fallback", "unavailable"]) {
    const label = appearanceSummary({ appearance_status: status });
    assert.ok(label && !label.includes("Active"));
  }
});
