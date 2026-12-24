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

export function frameRange<T extends Sample>(rows: T[], first: number, last: number) {
  if (!rows.length || (first <= rows[0].frame && last >= rows.at(-1)!.frame))
    return rows;
  return rows.slice(lowerBound(rows, first), lowerBound(rows, last + 1));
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
function traces(samples: Sample[]) {
  const segments: string[] = [],
    dots: string[] = [];
  let previous = -2;
  for (const s of samples) {
    if (s.observed) {
      segments.push(
        (connected(previous, s) ? "L" : "M") +
          s.x.toFixed(1) +
          " " +
          s.y.toFixed(1),
      );
      previous = s.frame;
    } else {
      if (s.recovery)
        dots.push(
          "M" +
            s.recovery.x.toFixed(1) +
            " " +
            s.recovery.y.toFixed(1) +
            "l.01 0",
        );
    }
  }
  return { d: segments.join(" "), dots: dots.join(" ") };
}
// Preserve identity when focus changes or a different car is removed.
export function carColor(id: number) {
  return shades[Math.max(0, id - 1) % shades.length];
}

export const sessionTrace = bySamples(traces);

export const trailSeconds = 1.2;
const fadeSteps = 24;

// Age follows video time, including pauses, jumps and sparse offline samples.
// Limit the SVG element count even when a recording has a high frame rate.
export function cameraTrail(
  rows: Sample[],
  frame: number,
  first: number,
  fps: number,
) {
  const span = Math.max(1, Math.round(fps * trailSeconds));
  const start = Math.max(first, frame - span);
  const parts: { opacity: number; d: string; dots: string }[] = [];
  const coord = (s: { x: number; y: number }) =>
    s.x.toFixed(1) + " " + s.y.toFixed(1);
  let lastEnd = -1;
  let previous: Sample | undefined;
  for (let i = lowerBound(rows, start); i < rows.length; i++) {
    const row = rows[i];
    if (row.frame > frame) break;
    const from = previous;
    previous = row;
    const hit = !row.observed && row.recovery;
    const join =
      from?.observed &&
      row.observed &&
      connected(from.frame, row);
    if (!join && !hit) continue;
    const age = (frame - row.frame) / span;
    if (age >= 1) continue;
    const opacity = 1 - Math.floor(age * fadeSteps) / fadeSteps;
    let part = parts.at(-1);
    if (!part || part.opacity !== opacity) {
      part = { opacity, d: "", dots: "" };
      parts.push(part);
      lastEnd = -1;
    }
    if (hit) part.dots += "M" + coord(hit) + "l.01 0";
    else if (join) {
      if (lastEnd !== from.frame) part.d += "M" + coord(from);
      part.d += "L" + coord(row);
      lastEnd = row.frame;
    }
  }
  return parts;
}
