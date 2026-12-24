import type { ResultCar, Sample, Video } from "../types";
import { lowerBound, sampleAtFrame } from "./paths.ts";

export function trackingStatus(s?: Sample | null) {
  if (!s) return "No data";
  if (s.state === "corrected") return "Corrected";
  if (s.reidentified) return "ReID match";
  if (s.state === "rf-confirmed") return "RF confirmed";
  if (s.state === "bidirectional") return "Bidirectional";
  if (s.state === "lost" && !s.recovery) return "Lost";
  if (!s.observed)
    return s.recovery
      ? "RF candidate"
      : s.state === "candidate"
        ? "Candidate"
        : "Predicted";
  return s.state === "initialized"
    ? "Start"
    : s.state === "reacquired"
      ? "Reacquired"
      : "Observed";
}

export type Tag = { x: number; y: number; fromX: number; fromY: number };

// Try the nearest free spot above or below a car before moving to the side.
export function cameraTags(
  cars: ResultCar[],
  frame: number,
  unit: number,
  view: { left: number; top: number; right: number; bottom: number },
) {
  const visible = cars.flatMap((car) => {
    const row = sampleAtFrame(car.samples, frame);
    if (!row?.observed) return [];
    const [x, y, w, h] = row.bbox;
    if (
      x > view.right ||
      x + w < view.left ||
      y > view.bottom ||
      y + h < view.top
    )
      return [];
    return [{ id: car.id, x: x + w / 2, y: y + h / 2, rx: w / 2, ry: h / 2 }];
  });
  const occupied = [...visible];
  const tags = new Map<number, Tag>();
  const rx = 13 * unit,
    ry = 10 * unit;
  const directions = [
    [0, -1],
    [0, 1],
    [-1, -1],
    [1, -1],
    [-1, 1],
    [1, 1],
    [-1, 0],
    [1, 0],
  ];
  for (const car of visible) {
    let best: Tag | undefined;
    let fewest = Infinity;
    for (const [dx, dy] of directions) {
      const fromX = car.x + dx * car.rx,
        fromY = car.y + dy * car.ry;
      const x = fromX + dx * (rx + 6 * unit),
        y = fromY + dy * (ry + 6 * unit);
      if (
        x - rx < view.left ||
        x + rx > view.right ||
        y - ry < view.top ||
        y + ry > view.bottom
      )
        continue;
      const overlaps = occupied.filter(
        (b) =>
          Math.abs(x - b.x) < rx + b.rx + unit &&
          Math.abs(y - b.y) < ry + b.ry + unit,
      ).length;
      if (overlaps < fewest) {
        best = { x, y, fromX, fromY };
        fewest = overlaps;
        if (!overlaps) break;
      }
    }
    if (best) {
      tags.set(car.id, best);
      occupied.push({ id: car.id, x: best.x, y: best.y, rx, ry });
    }
  }
  return tags;
}

// Smooth only the zoom. Reading adjacent samples keeps scrubbing deterministic.
export function cameraCrop(
  samples: Sample[],
  frame: number,
  video: Pick<Video, "width" | "height">,
  padding = 1.6,
) {
  const index = lowerBound(samples, frame);
  const row = samples[index];
  if (!row?.observed || row.frame !== frame) return null;

  let span = 0;
  let weight = 0;
  for (let i = index; i >= index - 5; i--) {
    const sample = samples[i];
    if (!sample?.observed || sample.frame !== frame + i - index) break;
    const w = 6 - (index - i);
    span += w * Math.max(sample.bbox[2], sample.bbox[3]);
    weight += w;
    if (sample.state === "corrected") break;
  }
  const width = Math.min(
    video.width,
    (video.height * 4) / 3,
    Math.max(
      16,
      video.width * 0.02,
      (padding * span) / weight,
      row.bbox[2] * 1.2,
      row.bbox[3] * 1.5,
    ),
  );
  const height = width * 0.75;
  return {
    x: Math.max(0, Math.min(video.width - width, row.x - width / 2)),
    y: Math.max(0, Math.min(video.height - height, row.y - height / 2)),
    width,
    height,
  };
}
