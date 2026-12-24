import type { Car, Point } from "./types";

export function dragBox([x, y]: Point, [endX, endY]: Point): Car["bbox"] {
  return [
    Math.min(x, endX),
    Math.min(y, endY),
    Math.abs(endX - x),
    Math.abs(endY - y),
  ];
}
