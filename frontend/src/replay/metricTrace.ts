import type { Lap, Point, ResultCar, Sample } from "../types";
import { frameRange } from "./paths.ts";
import { lapAt } from "./records.ts";

export const brakeMin = 1.5;
export const brakeMax = 8;
export const brakeStops = ["#ffcc66", "#ff803d", "#ff3348"];

export function brakeColor(value: number) {
  const t =
    Math.max(0, Math.min(1, (value - brakeMin) / (brakeMax - brakeMin))) * 2;
  const i = Math.min(1, Math.floor(t));
  const channel = (j: number, n: number) =>
    parseInt(brakeStops[j].slice(n, n + 2), 16);
  return (
    "rgb(" +
    [1, 3, 5]
      .map((n) =>
        Math.round(
          channel(i, n) + (channel(i + 1, n) - channel(i, n)) * (t - i),
        ),
      )
      .join(",") +
    ")"
  );
}

export type TracePoint = {
  sample: Sample;
  xy: Point;
  join: boolean;
  braking: boolean;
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

export function metricTrace(samples: Sample[], fps: number, bounds?: Bounds) {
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
      braking:
        sample.phase === "decel" &&
        Number.isFinite(sample.accel) &&
        sample.accel! <= -brakeMin,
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
  // Short spikes in the video estimate are poor evidence of braking.
  const minFrames = Math.max(2, Math.ceil(fps * 0.08));
  for (let start = 0; start < points.length;) {
    if (!points[start].braking) {
      start++;
      continue;
    }
    let end = start + 1;
    while (points[end]?.join && points[end].braking) end++;
    if (end - start < minFrames)
      for (let j = start; j < end; j++) points[j].braking = false;
    start = end;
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
