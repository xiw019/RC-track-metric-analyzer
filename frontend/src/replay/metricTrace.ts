import type { Lap, Point, ResultCar, Sample } from "../types";
import { frameRange } from "./paths.ts";
import { lapAt } from "./records.ts";

export type TracePoint = {
  sample: Sample;
  xy: Point;
  join: boolean;
};

type Bounds = Pick<Lap, "start_frame" | "end_frame">;

// Keep untimed portions of the recording separate from completed laps.
export function playbackSection(car: ResultCar, frame: number, selected?: Lap) {
  const pinned =
    selected && frame >= selected.start_frame && frame <= selected.end_frame
      ? selected
      : undefined;
  const lap = lapAt(car, frame, pinned);
  if (lap || !car.laps.length) return { lap, bounds: lap };
  let start_frame = car.samples[0]?.frame ?? frame;
  let end_frame = car.samples.at(-1)?.frame ?? frame;
  for (const l of car.laps) {
    if (l.end_frame < frame) start_frame = Math.max(start_frame, l.end_frame);
    if (l.start_frame > frame) end_frame = Math.min(end_frame, l.start_frame);
  }
  return { lap, bounds: { start_frame, end_frame } };
}

export function metricTrace(samples: Sample[], bounds?: Bounds) {
  const rows = bounds
    ? frameRange(samples, bounds.start_frame, bounds.end_frame)
    : samples;
  const points: TracePoint[] = [];
  // Average positions only within an uninterrupted observation run.
  for (const sample of rows) {
    if (!sample.observed || !sample.bev?.every(Number.isFinite)) continue;
    const join =
      sample.state !== "corrected" &&
      points.at(-1)?.sample.frame === sample.frame - 1;
    points.push({
      sample,
      xy: sample.bev,
      join,
    });
  }
  for (let i = 0; i < points.length; i++) {
    // A symmetric window keeps the actual anchors at gaps and lap boundaries.
    let [x, y] = points[i].sample.bev!;
    let n = 1;
    for (let d = 1; d <= 3; d++) {
      if (!points[i - d + 1].join || !points[i + d]?.join) break;
      const a = points[i - d].sample.bev!;
      const b = points[i + d].sample.bev!;
      x += a[0] + b[0];
      y += a[1] + b[1];
      n += 2;
    }
    points[i].xy = [x / n, y / n];
  }
  return points;
}

export function nearestPoint(
  points: TracePoint[],
  x: number,
  y: number,
  radius: number,
) {
  let hit: TracePoint | undefined,
    limit = radius ** 2;
  for (const pt of points) {
    const d = (pt.xy[0] - x) ** 2 + (pt.xy[1] - y) ** 2;
    if (d < limit) {
      limit = d;
      hit = pt;
    }
  }
  return hit;
}
