import type { Chrono, Lap, LapTrace, ResultCar } from "../types";

export type LapRef = { car: number; lap: number };

export const seconds = (t: number | null | undefined, digits = 3) =>
  t == null ? "—" : t.toFixed(digits);
export const signed = (t: number, digits = 3) =>
  (t > 0 ? "+" : t < 0 ? "−" : "±") + Math.abs(t).toFixed(digits);

export function trace(chrono: Chrono | undefined, ref?: LapRef) {
  return ref ? chrono?.cars[ref.car]?.laps[ref.lap] : undefined;
}

export function bestLap(car: ResultCar) {
  return car.laps.reduce<Lap | undefined>(
    (best, lap) => (!best || lap.lap_time < best.lap_time ? lap : best),
    undefined,
  );
}

/** Every lap of every car, fastest first. */
export function allLaps(cars: ResultCar[]) {
  return cars
    .flatMap((car) => car.laps.map((lap) => ({ car, lap })))
    .sort((a, b) => a.lap.lap_time - b.lap.lap_time);
}

/** Compare with the fastest lap of the session, or the next fastest when it is the lap itself. */
export function defaultComparison(cars: ResultCar[], shown?: LapRef): LapRef | undefined {
  const laps = allLaps(cars);
  const other =
    laps.find(({ car }) => car.id !== shown?.car) ??
    laps.find(({ car, lap }) => car.id !== shown?.car || lap.lap_number !== shown?.lap);
  return other && { car: other.car.id, lap: other.lap.lap_number };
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

/** Time gap to the other lap at the point this lap has reached. Positive is slower. */
export function gapAt(lap: LapTrace, other: LapTrace, elapsed: number) {
  return elapsed - valueAt(other.time, positionAt(lap, elapsed));
}

/** Gap along the lap, one value for each analysis point. */
export function gapTrace(lap: LapTrace, other: LapTrace) {
  return lap.time.map((t, i) => t - other.time[i]);
}

export function sectorDeltas(lap: LapTrace, other?: LapTrace) {
  return lap.sectors.map((t, i) => (other ? t - other.sectors[i] : null));
}

/** Median based cut, matching the server: laps 7% over the median are mistakes. */
export function cleanLaps(times: number[]) {
  const sorted = [...times].sort((a, b) => a - b);
  const m = sorted.length >> 1;
  const median = sorted.length % 2 ? sorted[m] : (sorted[m - 1] + sorted[m]) / 2;
  return times.map((t) => t < median * 1.07);
}

export function lapLabel(car: ResultCar, lap: Lap) {
  return `${car.name}, lap ${lap.lap_number} · ${seconds(lap.lap_time)}`;
}

export const GAIN = "#7aaaff";
export const LOSS = "#f1bb72";

/** Least squares map from floor metres to overhead pixels, taken from the samples. */
export function floorToOverhead(cars: ResultCar[]) {
  const rows: [number, number, number, number][] = [];
  for (const car of cars)
    for (const s of car.samples)
      if (s.world && s.bev && s.observed) rows.push([s.world[0], s.world[1], s.bev[0], s.bev[1]]);
  if (rows.length < 3) return undefined;
  // Normal equations for [x y 1] · A = [u v].
  const m = [0, 0, 0, 0, 0, 0, 0, 0, 0],
    bu = [0, 0, 0],
    bv = [0, 0, 0];
  for (const [x, y, u, v] of rows) {
    const r = [x, y, 1];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) m[i * 3 + j] += r[i] * r[j];
      bu[i] += r[i] * u;
      bv[i] += r[i] * v;
    }
  }
  const solve = (b: number[]) => {
    const a = m.slice(),
      x = b.slice();
    for (let c = 0; c < 3; c++) {
      let p = c;
      for (let r = c + 1; r < 3; r++) if (Math.abs(a[r * 3 + c]) > Math.abs(a[p * 3 + c])) p = r;
      for (let k = 0; k < 3; k++) [a[c * 3 + k], a[p * 3 + k]] = [a[p * 3 + k], a[c * 3 + k]];
      [x[c], x[p]] = [x[p], x[c]];
      const d = a[c * 3 + c];
      if (Math.abs(d) < 1e-12) return undefined;
      for (let r = 0; r < 3; r++) {
        if (r === c) continue;
        const f = a[r * 3 + c] / d;
        for (let k = 0; k < 3; k++) a[r * 3 + k] -= f * a[c * 3 + k];
        x[r] -= f * x[c];
      }
    }
    return x.map((v, i) => v / a[i * 3 + i]);
  };
  const U = solve(bu),
    V = solve(bv);
  if (!U || !V) return undefined;
  return ([x, y]: [number, number]): [number, number] => [
    U[0] * x + U[1] * y + U[2],
    V[0] * x + V[1] * y + V[2],
  ];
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
