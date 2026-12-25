import type { Point, Sample } from "../types";

// Results replace their sample arrays on a new analysis or a calibration edit.
// Weak keys let the previous recording go when the workspace moves on.
export function bySamples<T, S extends Sample = Sample>(build: (samples: S[]) => T) {
  const cache = new WeakMap<S[], T>();
  return (samples: S[]) => {
    if (!cache.has(samples)) cache.set(samples, build(samples));
    return cache.get(samples)!;
  };
}

// The first row outside the ordered prefix, or rows.length when all qualify.
export function partitionPoint<T>(rows: readonly T[], frame: number, before: (row: T, frame: number) => boolean) {
  let lo = 0,
    hi = rows.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (before(rows[mid], frame)) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// Portable reviews may omit frames, so array offsets need not equal elapsed frames.
const beforeFrame = (row: Pick<Sample, "frame">, frame: number) => row.frame < frame;
export function lowerBound(rows: Pick<Sample, "frame">[], frame: number) {
  return partitionPoint(rows, frame, beforeFrame);
}

// Keep the first exact match, including an unobserved row used for estimates.
export function sampleAtFrame<T extends Sample>(rows: T[], frame: number) {
  const row = rows[lowerBound(rows, frame)];
  return row?.frame === frame ? row : null;
}

function* partialRange(rows: Sample[], first: number, end: number) {
  for (let i = lowerBound(rows, first); i < rows.length && rows[i].frame < end; i++)
    yield rows[i];
}

// A whole timeline can iterate its array directly. A moving trail can visit
// just its own interval without slicing another array for every video frame.
export function samplesBetween(rows: Sample[], first: number, end: number) {
  if (!rows.length || (first <= rows[0].frame && end > rows.at(-1)!.frame))
    return rows;
  return partialRange(rows, first, end);
}

export type Located = Sample & { bev: Point };

export const overheadSamples = bySamples((samples) =>
  samples.filter((s): s is Located => !!s.observed && !!s.bev?.every(Number.isFinite)),
);

export function connected(previousFrame: number | undefined, sample: Sample) {
  return previousFrame === sample.frame - 1 && sample.state !== "corrected";
}

const shades = [
  "#69d4b1",
  "#fa9186",
  "#bca7f9",
  "#f5c778",
  "#8db9ff",
  "#e99dc5",
];
// Preserve identity when focus changes or a different car is removed.
export function carColor(id: number) {
  return shades[Math.max(0, id - 1) % shades.length];
}
