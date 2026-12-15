import assert from "node:assert/strict";
import test from "node:test";
import { cameraTrail } from "../src/replay/paths.ts";
import {
  accelerationText,
  displaySettings,
  displaySpeed,
  speedCeiling,
  speedColor,
  speedFraction,
  speedLabel,
  speedStops,
  speedTicks,
  trendFor,
  trends,
  unknownSpeed,
} from "../src/replay/speedColors.ts";

const point = (frame) => ({ frame, observed: true, x: frame, y: 0 });
const cars = (...speeds) =>
  speeds.map((top_speed) => ({ stats: { top_speed } }));

test("Display preferences validate units and path modes independently", () => {
  const defaults = { mode: "speed", unit: "km/h" };
  assert.deepEqual(displaySettings(), defaults);
  assert.deepEqual(displaySettings(null), defaults);
  assert.deepEqual(displaySettings({ mode: "junk", unit: "mph" }), {
    mode: "speed",
    unit: "mph",
  });
  assert.deepEqual(displaySettings({ mode: "trend", unit: "m/s" }), {
    mode: "trend",
    unit: "km/h",
  });
});

test("Unit conversion preserves raw speed and uses one scale for every car", () => {
  const grid = cars(25.22, 25.92);
  const max = speedCeiling(grid);
  assert.equal(displaySpeed(1.609344, "mph"), 1);
  assert.equal(displaySpeed(0, "mph"), 0);
  assert.equal(speedLabel(20.1, "mph"), "12.5 mph");
  assert.equal(speedLabel(20.1, "km/h"), "20.1 km/h");
  assert.deepEqual(speedTicks(max, "mph"), ["0", "5.6", "11.2", "16.8"]);
  assert.deepEqual(speedTicks(max, "km/h"), ["0", "9", "18", "27"]);
  assert.deepEqual(grid, cars(25.22, 25.92));
  for (const reading of [undefined, null, NaN, Infinity, -1]) {
    assert.equal(displaySpeed(reading, "mph"), null);
    assert.equal(speedLabel(reading, "mph"), "No speed data");
  }
});

test("Trend colors use the recorded phase and keep gaps separate from steady speed", () => {
  const observed = { observed: true, speed: 20 };
  const phases = [
    ["accel", 4.1],
    ["steady", 0],
    ["decel", -2.1],
  ];
  for (const [phase, accel] of phases) {
    const sample = { ...observed, phase, accel };
    assert.equal(trendFor(sample), trends[phase]);
    assert.equal(trendFor({ ...sample, observed: false }), trends.unknown);
    assert.equal(trendFor({ ...sample, accel: null }), trends.unknown);
  }
  assert.equal(trendFor(), trends.unknown);
  assert.equal(trendFor({ ...observed, accel: 1 }), trends.unknown);
  assert.equal(accelerationText(4.1), "+4.1");
  assert.equal(accelerationText(-2.1), "-2.1");
  assert.equal(accelerationText(-0.03), "0.0");
  assert.equal(accelerationText(null), "—");
});

test("A camera trail fades by video time, even when seeking backwards", () => {
  const rows = Array.from({ length: 80 }, (_, i) => point(i));
  const parts = cameraTrail(rows, 35, 10, 10);
  assert.equal(parts.length, 12);
  assert.equal(parts[0].d, "M23.0 0.0L24.0 0.0");
  assert.equal(parts.at(-1).d, "M34.0 0.0L35.0 0.0");
  assert.equal(parts.at(-1).opacity, 1);
  assert.equal(parts.find((p) => p.d.endsWith("L29.0 0.0")).opacity, 0.5);
  assert(parts.every((p, i) => !i || p.opacity > parts[i - 1].opacity));
  assert.deepEqual(cameraTrail(rows, 10, 10, 10), []);
  assert.equal(cameraTrail(rows, 11, 10, 10)[0].d, "M10.0 0.0L11.0 0.0");
  assert.deepEqual(cameraTrail(rows, 35, 10, 10), parts);
  assert.deepEqual(cameraTrail(rows, 100, 10, 10), []);
});

test("Gaps, manual fixes and candidate dots do not join camera segments", () => {
  const rows = [
    point(0),
    point(1),
    point(3),
    { ...point(4), state: "corrected" },
    point(5),
    { frame: 6, observed: false, recovery: { x: 20, y: 1 } },
    point(7),
    point(8),
  ];
  const parts = cameraTrail(rows, 8, 0, 240);
  assert.equal(
    parts.map((p) => p.d).join(""),
    "M0.0 0.0L1.0 0.0M4.0 0.0L5.0 0.0M7.0 0.0L8.0 0.0",
  );
  assert.equal(parts.map((p) => p.dots).join(""), "M20.0 1.0l.01 0");
  assert.equal(
    cameraTrail(rows, 18, 0, 10).some((p) => p.dots),
    false,
  );
});

test("Camera geometry stays bounded on long recordings and fast cameras", () => {
  const rows = Array.from({ length: 40000 }, (_, i) => point(i));
  for (const fps of [23.976, 60, 120, 240]) {
    const parts = cameraTrail(rows, 36000, 0, fps);
    const d = parts.map((p) => p.d).join("");
    assert(parts.length <= 24);
    assert(d.startsWith("M" + (36000 - Math.round(fps * 1.2)) + ".0 "));
    assert(d.endsWith("L36000.0 0.0"));
    assert.equal(d.split("L").length - 1, Math.round(fps * 1.2));
  }
});

test("One scale covers every car with four anchors and intermediate shades", () => {
  const max = speedCeiling(cars(25.22, 25.92, null));
  assert.equal(max, 27);
  assert.equal(speedCeiling(cars(null, 25.92, 25.22)), max);
  assert.equal(speedCeiling(cars(27)), max);
  assert.deepEqual(
    [0, 9, 18, 27].map((v) => speedColor(speedFraction(v, max))),
    speedStops,
  );
  assert.deepEqual(speedStops, ["#ff504b", "#ffda42", "#4195ff", "#38e991"]);
  assert.equal(speedColor(speedFraction(28, max)), speedStops[3]);
  const shades = new Set(
    Array.from({ length: 101 }, (_, i) => speedColor(i / 100)),
  );
  assert.equal(shades.size, 101);
});

test("Missing speeds are distinct from a stopped car", () => {
  assert.equal(speedCeiling(cars(null, NaN, -2, Infinity)), null);
  assert.equal(speedCeiling(cars(0)), 3);
  assert.equal(speedLabel(0), "0.0 km/h");
  assert.equal(speedColor(speedFraction(0, 3)), speedStops[0]);
  for (const value of [undefined, null, NaN, Infinity, -0.1]) {
    assert.equal(speedColor(speedFraction(value, 30)), unknownSpeed);
    assert.equal(speedLabel(value), "No speed data");
  }
});
