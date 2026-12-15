import type { BirdProjection, Point } from "../types";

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
  view: BirdProjection,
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
