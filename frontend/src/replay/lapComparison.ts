import type { Chrono, Lap, LapTrace, Point, ResultCar, Sample } from "../types";
import { frameRange } from "./paths.ts";
import { traceFrame, trace, type LapRef } from "./chrono.ts";
import { displaySpeed, type SpeedUnit } from "./speedColors.ts";

export type Run = { car: ResultCar; lap: Lap; profile: LapTrace };
export type Course = Chrono & { length: number; path: Point[] };
export type Pair = { a: Run; b: Run; course: Course };
export type Channel = "Speed" | "Accel" | "Lateral G";
export const finitePoint = (p?: Point | null): p is Point =>
  !!p && p.length === 2 && p.every(Number.isFinite);

export function comparisonPair(
  chrono: Chrono | undefined,
  cars: ResultCar[],
  focus?: ResultCar,
  lap?: Lap,
  other?: LapRef,
): Pair | undefined {
  if (
    !focus ||
    !lap ||
    !other ||
    !chrono?.length ||
    !Number.isFinite(chrono.length) ||
    chrono.length <= 0 ||
    !chrono.path ||
    chrono.path.length < 2 ||
    !chrono.path.every(finitePoint)
  )
    return;
  const rival = cars.find((c) => c.id === other.car),
    second = rival?.laps.find((l) => l.lap_number === other.lap);
  if (!rival || !second || second === lap) return;
  const first = trace(chrono, { car: focus.id, lap: lap.lap_number }),
    next = trace(chrono, other);
  if (!first || !next) return;
  for (const t of [first, next]) {
    if (
      !Array.isArray(t.time) ||
      !Array.isArray(t.speed) ||
      !Array.isArray(t.sectors) ||
      t.time.length !== chrono.path.length ||
      t.speed.length !== t.time.length ||
      t.sectors.length !== 3 ||
      !t.sectors.every(Number.isFinite) ||
      t.time.some((v, i) => !Number.isFinite(v) || (i > 0 && v < t.time[i - 1]))
    )
      return;
  }
  if ([lap, second].some((l) => l.end_frame <= l.start_frame || !(l.lap_time > 0))) return;
  return {
    a: { car: focus, lap, profile: first },
    b: { car: rival, lap: second, profile: next },
    course: chrono as Course,
  };
}

// Samples can start partway through a recording and can omit lost frames.
export function align(run: Run) {
  const { car, lap, profile } = run;
  const rows = frameRange(car.samples, lap.start_frame, lap.end_frame);
  const byFrame = new Map(rows.map((s) => [s.frame, s]));
  const times = profile.time.slice();
  times[times.length - 1] = lap.lap_time;
  const samples = times.map((time) => byFrame.get(traceFrame(lap, time)));
  return { ...run, rows, byFrame, times, samples };
}
export type Aligned = ReturnType<typeof align>;
export function channelData(run: Aligned, channel: Channel, unit: SpeedUnit) {
  return run.samples.map((s, i) => {
    if (!s?.observed) return null;
    const n =
      channel === "Speed"
        ? displaySpeed(run.profile.speed[i], unit)
        : channel === "Accel"
          ? s.accel
          : s.g_lat;
    return n != null && Number.isFinite(n) ? n : null;
  });
}

export function mapProjection(course: Point[], tracks: Sample[][]) {
  let xmin = Infinity,
    ymin = Infinity,
    xmax = -Infinity,
    ymax = -Infinity;
  function include([x, y]: Point) {
    xmin = Math.min(xmin, x);
    ymin = Math.min(ymin, y);
    xmax = Math.max(xmax, x);
    ymax = Math.max(ymax, y);
  }
  course.forEach(include);
  for (const rows of tracks)
    for (const s of rows) if (s.observed && finitePoint(s.world)) include(s.world);
  const scale = Math.min(486 / Math.max(0.01, xmax - xmin), 300 / Math.max(0.01, ymax - ymin));
  return ([x, y]: Point): Point => [
    300 + (x - (xmax + xmin) / 2) * scale,
    206 + (y - (ymax + ymin) / 2) * scale,
  ];
}

export function worldLine(rows: Sample[], project: (p: Point) => Point) {
  let d = "",
    last = -2;
  for (const s of rows) {
    if (!s.observed || !finitePoint(s.world)) continue;
    d += (last + 1 === s.frame && s.state !== "corrected" ? "L" : "M") + coords(project(s.world));
    last = s.frame;
  }
  return d;
}
export const coords = ([x, y]: Point) => x.toFixed(2) + "," + y.toFixed(2);
export const clamp = (v: number, max: number) => Math.max(0, Math.min(max, v));
export function closestIndex(points: (Point | undefined)[], [x, y]: Point, radius = 40) {
  let found: number | undefined;
  points.forEach((p, i) => {
    if (p) {
      const d = Math.hypot(p[0] - x, p[1] - y);
      if (d < radius) {
        found = i;
        radius = d;
      }
    }
  });
  return found;
}
