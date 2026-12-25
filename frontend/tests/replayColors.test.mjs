import assert from "node:assert/strict";
import test from "node:test";
import {
  displayUnit,
  displaySpeed,
  speedCeiling,
  speedColor,
  speedFraction,
  speedStops,
  speedTicks,
  trendFor,
  trends,
  unknownSpeed,
} from "../src/replay/speedColors.ts";

const point = (frame) => ({ frame, observed: true, x: frame, y: 0 });
const cars = (...speeds) =>
  speeds.map((peak_speed) => ({ summary: { peak_speed } }));

test("The display preference accepts only a known unit", () => {
  assert.equal(displayUnit(), "km/h");
  assert.equal(displayUnit(null), "km/h");
  assert.equal(displayUnit({ mode: "junk", unit: "mph" }), "mph");
  assert.equal(displayUnit({ mode: "trend", unit: "m/s" }), "km/h");
});

test("Unit conversion preserves raw speed and uses one scale for every car", () => {
  const grid = cars(25.22, 25.92);
  const max = speedCeiling(grid);
  assert.equal(displaySpeed(1.609344, "mph"), 1);
  assert.equal(displaySpeed(0, "mph"), 0);
  assert.deepEqual(speedTicks(max, "mph"), ["0", "5.6", "11.2", "16.8"]);
  assert.deepEqual(speedTicks(max, "km/h"), ["0", "9", "18", "27"]);
  assert.deepEqual(grid, cars(25.22, 25.92));
  for (const reading of [undefined, null, NaN, Infinity, -1])
    assert.equal(displaySpeed(reading, "mph"), null);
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
  assert.equal(speedColor(speedFraction(0, 3)), speedStops[0]);
  for (const value of [undefined, null, NaN, Infinity, -0.1])
    assert.equal(speedColor(speedFraction(value, 30)), unknownSpeed);
});
