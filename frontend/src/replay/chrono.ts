import type { BirdProjection, Chrono, Lap, LapTrace, Point, ResultCar } from "../types";
import { fastest } from "./records.ts";

export type LapRef = { car: number; lap: number };

export const seconds = (t: number | null | undefined, digits = 3) =>
  t == null ? "—" : t.toFixed(digits);
export const signed = (t: number, digits = 3) =>
  (t > 0 ? "+" : t < 0 ? "−" : "±") + Math.abs(t).toFixed(digits);

export function trace(chrono: Chrono | undefined, ref?: LapRef) {
  return ref ? chrono?.cars[ref.car]?.laps[ref.lap] : undefined;
}

/** Prefer another car. Only search the shown car's laps when no other car has a lap. */
export function defaultComparison(cars: ResultCar[], shown?: LapRef): LapRef | undefined {
  let owner: ResultCar | undefined;
  let best: Lap | undefined;
  for (const car of cars) {
    if (car.id === shown?.car) {
      owner ??= car;
      continue;
    }
    const lap = fastest(car);
    if (lap && (!best || lap.lap_time < best.lap_time)) {
      owner = car;
      best = lap;
    }
  }
  if (!owner) return;
  best ??= fastest(owner, shown?.lap);
  return best && { car: owner.id, lap: best.lap_number };
}

// The analysis engine spreads lap time across the inclusive frame interval.
// Its distance samples are evenly spaced, but the time between them varies.
export function traceSeconds(lap: Lap, frame: number) {
  if (frame < lap.start_frame || frame > lap.end_frame) return undefined;
  if (frame === lap.end_frame) return lap.lap_time;
  return ((frame - lap.start_frame) / (lap.end_frame - lap.start_frame)) * lap.lap_time;
}

export function traceFrame(lap: Lap, elapsed: number) {
  const fraction = Math.min(1, Math.max(0, elapsed / lap.lap_time));
  return lap.start_frame + Math.round(fraction * (lap.end_frame - lap.start_frame));
}

export function sectorStart(lap: LapTrace, index: number) {
  let t = 0;
  for (let i = 0; i < index; i++) t += lap.sectors[i];
  return t;
}

export function positionAt(lap: LapTrace, elapsed: number) {
  const xs = lap.time;
  const last = xs.length - 1;
  if (elapsed <= xs[0]) return 0;
  if (elapsed >= xs[last]) return last;
  let lo = 0,
    hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= elapsed) lo = mid;
    else hi = mid;
  }
  return lo + (elapsed - xs[lo]) / (xs[hi] - xs[lo] || 1);
}

export function valueAt(values: number[], position: number) {
  const i = Math.floor(position);
  if (i >= values.length - 1) return values[values.length - 1];
  return values[i] + (position - i) * (values[i + 1] - values[i]);
}

/** Gap along the lap, one value for each analysis point. */
export function gapTrace(lap: LapTrace, other: LapTrace) {
  return lap.time.map((t, i) => t - other.time[i]);
}

export const GAIN = "#7aaaff";
export const LOSS = "#f1bb72";

// Manual calibration can anchor the grid at a corner other than world (0, 0).
// maskOrigin is the floor position in metres at the top left of the image.
export function overheadOrigin({ maskOrigin, gridOrigin, ppm }: BirdProjection): Point {
  return maskOrigin ? [-maskOrigin[0] * ppm, -maskOrigin[1] * ppm] : gridOrigin;
}

export function floorToOverhead(view: BirdProjection) {
  const [u, v] = overheadOrigin(view);
  return ([x, y]: Point): Point => [u + x * view.ppm, v + y * view.ppm];
}

/** Colour each stretch of the lap by whether it gained or lost time. */
export function gainColors(lap: LapTrace, other: LapTrace) {
  const gap = gapTrace(lap, other);
  return gap.map((_, i) => {
    const a = gap[Math.max(0, i - 2)],
      b = gap[Math.min(gap.length - 1, i + 2)];
    return b <= a ? GAIN : LOSS;
  });
}
