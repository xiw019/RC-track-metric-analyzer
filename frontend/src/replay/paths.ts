import type { Sample } from "../types";

// Results replace their sample arrays on a new analysis or a calibration edit.
// Weak keys let the previous recording go when the workspace moves on.
export function bySamples<T>(build: (samples: Sample[]) => T) {
  const cache = new WeakMap<Sample[], T>();
  return (samples: Sample[]) => {
    if (!cache.has(samples)) cache.set(samples, build(samples));
    return cache.get(samples)!;
  };
}

// A portable review may omit missing frames. Search ordered frame numbers
// instead of assuming that array offsets always equal elapsed frames.
function lowerBound(rows: Sample[], frame: number) {
  let lo = 0,
    hi = rows.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (rows[mid].frame < frame) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function frameRange(rows: Sample[], first: number, last: number) {
  if (!rows.length || (first <= rows[0].frame && last >= rows.at(-1)!.frame))
    return rows;
  return rows.slice(lowerBound(rows, first), lowerBound(rows, last + 1));
}

const shades = [
  "#69d4b1",
  "#fa9186",
  "#bca7f9",
  "#f5c778",
  "#8db9ff",
  "#e99dc5",
];
export function traces(samples: Sample[]) {
  const segments: string[] = [],
    dots: string[] = [],
    holes: { start: number; end: number }[] = [];
  let previous = -2;
  for (const s of samples) {
    if (s.observed) {
      segments.push(
        (previous === s.frame - 1 && s.state !== "corrected" ? "L" : "M") +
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
      const tail = holes.at(-1);
      if (tail?.end === s.frame - 1) tail.end = s.frame;
      else holes.push({ start: s.frame, end: s.frame });
    }
  }
  return { d: segments.join(" "), dots: dots.join(" "), holes };
}
// Preserve identity when focus changes or a different car is removed.
export function carColor(id: number) {
  return shades[Math.max(0, id - 1) % shades.length];
}

export const sessionTrace = bySamples(traces);
