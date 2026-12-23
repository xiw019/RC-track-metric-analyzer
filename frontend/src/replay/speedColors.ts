import type { ResultCar, Sample } from "../types";

export type SpeedUnit = "km/h" | "mph";
export type PathMode = "speed" | "trend";
export type DisplaySettings = { mode: PathMode; unit: SpeedUnit };

export function displaySettings(
  value?: Partial<DisplaySettings> | null,
): DisplaySettings {
  return {
    mode: value?.mode === "trend" ? "trend" : "speed",
    unit: value?.unit === "mph" ? "mph" : "km/h",
  };
}

// Use the same stops in the live view, the guide and the exported map.
export const speedStops = ["#ff504b", "#ffda42", "#4195ff", "#38e991"];
export const unknownSpeed = "#abb4c2";
export const speedRamp =
  "linear-gradient(to right, " + speedStops.join(", ") + ")";

export const trends = {
  accel: { label: "Accelerating", short: "Accel", color: "#60d3a9" },
  steady: { label: "Steady", short: "Steady", color: "#7ecce6" },
  decel: { label: "Slowing", short: "Decel", color: "#f4867e" },
  unknown: { label: "No data", short: "No data", color: unknownSpeed },
};

export function trendFor(sample?: Sample) {
  if (!sample?.observed || !Number.isFinite(sample.accel))
    return trends.unknown;
  return trends[sample.phase ?? "unknown"] ?? trends.unknown;
}

export function accelerationText(value: number | null | undefined) {
  if (value == null || !Number.isFinite(value)) return "—";
  return (
    (value >= 0.05 ? "+" : "") + (Math.abs(value) < 0.05 ? 0 : value).toFixed(1)
  );
}

export function isSpeed(value: number | null | undefined): value is number {
  return value != null && Number.isFinite(value) && value >= 0;
}

// Analysis, track colors and data exports always use the original km/h values.
export function displaySpeed(kmh: number | null | undefined, unit: SpeedUnit) {
  if (!isSpeed(kmh)) return null;
  return unit === "mph" ? kmh / 1.609344 : kmh;
}

export function speedTicks(max: number, unit: SpeedUnit) {
  return speedStops.map((_, i) => {
    const speed = displaySpeed((max * i) / (speedStops.length - 1), unit);
    return speed == null ? "—" : String(Number(speed.toFixed(1)));
  });
}

// Keep the scale fixed across cars, laps and the moving five second window.
// Round up in thirds so every color stop has an integer km/h label.
export function speedCeiling(cars: ResultCar[]) {
  let peak: number | null = null;
  for (const car of cars) {
    const top = car.stats.top_speed;
    if (isSpeed(top)) peak = Math.max(peak ?? 0, top);
  }
  return peak == null ? null : Math.max(3, Math.ceil(peak / 3) * 3);
}

export function speedFraction(
  speed: number | null | undefined,
  max: number | null,
) {
  if (!isSpeed(speed) || !max) return null;
  return Math.min(1, speed / max);
}

// A lookup avoids parsing colors or allocating strings for each recorded frame.
const steps = 240;
const palette = Array.from({ length: steps + 1 }, (_, index) => {
  const position = (index / steps) * (speedStops.length - 1);
  const i = Math.min(speedStops.length - 2, Math.floor(position));
  const channel = (stop: number, n: number) =>
    parseInt(speedStops[stop].slice(n, n + 2), 16);
  return (
    "#" +
    [1, 3, 5]
      .map((n) => {
        const a = channel(i, n),
          b = channel(i + 1, n);
        return Math.round(a + (b - a) * (position - i))
          .toString(16)
          .padStart(2, "0");
      })
      .join("")
  );
});

export function speedColor(fraction: number | null) {
  return fraction == null
    ? unknownSpeed
    : palette[Math.round(fraction * steps)];
}

export function measuredSpeedColor(speed: Sample["speed"], ceiling: number | null) {
  return speedColor(speedFraction(speed, ceiling));
}

export function speedLabel(
  speed: number | null | undefined,
  unit: SpeedUnit = "km/h",
) {
  const value = displaySpeed(speed, unit);
  return value == null ? "No speed data" : value.toFixed(1) + " " + unit;
}
