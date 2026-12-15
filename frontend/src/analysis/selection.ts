import type { Car } from "../types";

export type Suggestion = {
  bbox: Car["bbox"];
  score: number;
  x: number;
  y: number;
};

export function sameCenter(
  [x, y, w, h]: Car["bbox"],
  [u, v, a, b]: Car["bbox"],
) {
  return Math.hypot(x + w / 2 - u - a / 2, y + h / 2 - v - b / 2) < 1;
}

// A new detection is additive. Manual placement still adjusts the active box.
export function selectionTarget(
  cars: Car[],
  active: number,
  detection?: Car["bbox"],
) {
  return cars.find((car) =>
    detection ? sameCenter(car.bbox, detection) : car.id === active,
  );
}

export function cropForCar(
  [x, y, w, h]: Car["bbox"],
  width: number,
  height: number,
) {
  const crop = Math.min(width, height * 2, Math.max(w * 1.55, h * 2.6));
  const left = Math.max(0, Math.min(width - crop, x + w / 2 - crop / 2));
  const top = Math.max(0, Math.min(height - crop / 2, y + h / 2 - crop / 4));
  return [left, top, crop, crop / 2].join(" ");
}
