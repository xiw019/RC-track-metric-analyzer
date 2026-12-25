import type { BirdProjection, Point, ResultCar } from "../types";

// The map crop can change when a different interval or lineup is tracked.
export function floorLine(view: BirdProjection, points: Point[]) {
  const { maskOrigin, ppm, planeKey } = view;
  if (!maskOrigin || !planeKey || !(ppm > 0))
    throw new Error("Reopen the overhead view to update the track scale.");
  return {
    plane_key: planeKey,
    finish: points.map(([x, y]) => [
      maskOrigin[0] + x / ppm,
      maskOrigin[1] + y / ppm,
    ]),
  };
}

export function mapPoint(
  view: Pick<BirdProjection, "width" | "height">,
  rect: Pick<DOMRect, "width" | "height" | "left" | "top">,
  x: number,
  y: number,
): Point {
  return [
    Math.max(
      0,
      Math.min(view.width - 1, ((x - rect.left) * view.width) / rect.width),
    ),
    Math.max(
      0,
      Math.min(view.height - 1, ((y - rect.top) * view.height) / rect.height),
    ),
  ];
}

export const lineLength = (points: Point[]) =>
  points.length === 2
    ? Math.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1])
    : 0;

// A crossing just outside the segment may be a wider racing line. Never
// extend the gate automatically as it could reach a neighboring lane.
export function nearbyPass(
  cars: ResultCar[] | undefined,
  points: Point[],
  ppm: number,
) {
  const length = lineLength(points);
  if (!cars?.length || length < 2 || !(ppm > 0)) return;
  const [[x, y], [bx, by]] = points;
  const dx = (bx - x) / length, dy = (by - y) / length;
  const margin = Math.min(length * 0.2, ppm * 0.2);
  for (const car of cars) {
    let inside = 0, beyondA = 0, beyondB = 0;
    for (let i = 1; i < car.samples.length; i++) {
      const a = car.samples[i - 1], b = car.samples[i];
      if (!a.observed || !b.observed || !a.bev || !b.bev || b.frame !== a.frame + 1) continue;
      const p = (a.bev[1] - y) * dx - (a.bev[0] - x) * dy;
      const q = (b.bev[1] - y) * dx - (b.bev[0] - x) * dy;
      if ((p < 0) === (q < 0)) continue;
      const t = p / (p - q);
      const along = (a.bev[0] - x + t * (b.bev[0] - a.bev[0])) * dx
                  + (a.bev[1] - y + t * (b.bev[1] - a.bev[1])) * dy;
      // Require a pass inside the gate by this car in the same direction.
      const direction = p < 0 ? 1 : 2;
      if (along >= 0 && along <= length) inside |= direction;
      else if (along < 0 && along >= -margin) beyondA |= direction;
      else if (along > length && along <= length + margin) beyondB |= direction;
      if (inside & beyondA) return { name: car.name, end: "A" };
      if (inside & beyondB) return { name: car.name, end: "B" };
    }
  }
}
