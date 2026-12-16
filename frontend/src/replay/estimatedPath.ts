import type { Point, Sample } from "../types";

// These segments belong only to the display. Never add points to the recorded samples.
export type Estimate = { start: number; end: number; from: Point; to: Point };
const maxSeconds = 0.5;
export const estimatedInk = "#edf3ff";

export function estimateGaps(
  samples: Sample[],
  fps: number,
  topSpeed: number | null,
  ppm?: number,
) {
  const gaps: Estimate[] = [];
  if (
    !Number.isFinite(fps) ||
    fps <= 0 ||
    (ppm !== undefined && (!Number.isFinite(ppm) || ppm <= 0))
  )
    return gaps;
  let last: Sample | undefined;
  for (const s of samples) {
    if (s.state === "corrected") last = undefined;
    if (!s.observed) continue;
    const a = last;
    last = s;
    if (!a || s.frame <= a.frame + 1) continue;
    const duration = (s.frame - a.frame) / fps;
    if (duration > maxSeconds) continue;
    const from: Point | null | undefined =
      ppm === undefined ? [a.x, a.y] : a.bev;
    const to: Point | null | undefined = ppm === undefined ? [s.x, s.y] : s.bev;
    if (!from?.every(Number.isFinite) || !to?.every(Number.isFinite)) continue;
    // Allow for tracking jitter, but reject jumps across the circuit.
    // Without calibration, compare image motion to the size of the car.
    const limit =
      ppm === undefined
        ? Math.max(...a.bbox.slice(2), ...s.bbox.slice(2)) *
          (0.6 + 65 * duration)
        : ppm * (0.06 + (duration * Math.max(35, (topSpeed ?? 0) * 1.6)) / 3.6);
    if (!(Math.hypot(to[0] - from[0], to[1] - from[1]) <= limit)) continue;
    gaps.push({ start: a.frame, end: s.frame, from, to });
  }
  return gaps;
}

export function atFrame(gap: Estimate, frame: number): Point {
  const t = (frame - gap.start) / (gap.end - gap.start);
  return [
    gap.from[0] + (gap.to[0] - gap.from[0]) * t,
    gap.from[1] + (gap.to[1] - gap.from[1]) * t,
  ];
}

// Return only intervals intersecting the requested time window.
export function between(gaps: Estimate[], first: number, last: number) {
  let lo = 0,
    hi = gaps.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (gaps[mid].end <= first) lo = mid + 1;
    else hi = mid;
  }
  let end = lo;
  while (end < gaps.length && gaps[end].start < last) end++;
  return gaps.slice(lo, end);
}

export function estimatedPosition(gaps: Estimate[], frame: number) {
  const gap = between(gaps, frame, frame)[0];
  return gap ? atFrame(gap, frame) : undefined;
}

// Anchor each dash pattern to its own segment, even for a single missed frame.
export function dashSize({ from, to }: Estimate, width: number) {
  const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
  return Math.max(
    0.01,
    length / (2 * Math.max(2, Math.round(length / (3.2 * width))) - 1),
  );
}

export function drawEstimates(
  ctx: CanvasRenderingContext2D,
  gaps: Estimate[],
  width: number,
) {
  ctx.save();
  ctx.lineCap = "butt";
  for (const gap of gaps) {
    const dash = dashSize(gap, width);
    ctx.beginPath();
    ctx.moveTo(...gap.from);
    ctx.lineTo(...gap.to);
    ctx.setLineDash([]);
    ctx.strokeStyle = "#0a1222";
    ctx.lineWidth = width * 1.85;
    ctx.stroke();
    ctx.setLineDash([dash, dash]);
    ctx.strokeStyle = estimatedInk;
    ctx.lineWidth = width;
    ctx.stroke();
  }
  ctx.restore();
}

export function nearestEstimate(
  gaps: Estimate[],
  x: number,
  y: number,
  radius: number,
) {
  let hit: number | undefined;
  for (const { from, to, start, end } of gaps) {
    const dx = to[0] - from[0],
      dy = to[1] - from[1];
    const t = ((x - from[0]) * dx + (y - from[1]) * dy) / (dx * dx + dy * dy);
    if (!(t > 0 && t < 1)) continue;
    const d = Math.hypot(x - from[0] - dx * t, y - from[1] - dy * t);
    if (d < radius) {
      radius = d;
      hit = Math.max(
        start + 1,
        Math.min(end - 1, Math.round(start + (end - start) * t)),
      );
    }
  }
  return hit;
}
