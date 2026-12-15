import type { Point } from "../types";

// The pictures come from one 3D scene. Coordinates here are in 50 cm tiles,
// so the camera picture and the overhead map show the same physical points.
export const stage = { width: 440, height: 250 };

export function tilePoint(x: number, y: number, overhead = false): Point {
  if (overhead) return [20 + 50 * x, 25 + 50 * y];
  // Projection of the floor in images/camera.webp.
  const depth = 1 + 0.015733 * x - 0.088103 * y;
  return [
    (57.020885 + 39.823065 * x - 12.889512 * y) / depth,
    (94.255684 - 1.932999 * x + 10.824782 * y) / depth,
  ];
}

export const crossing = tilePoint(5, 3);
export const misplaced = tilePoint(5.8, 3.4);

export function onCrossing([x, y]: Point) {
  return Math.hypot(x - crossing[0], y - crossing[1]) <= 15;
}

export function tileGrid(overhead: boolean) {
  const p = (x: number, y: number) => tilePoint(x, y, overhead);
  const [left, right, top, bottom] = overhead ? [-1, 9, -1, 5] : [-5, 16, -8, 5];
  let lines = "";
  for (let x = left; x <= right; x++) lines += `M${p(x, top)}L${p(x, bottom)}`;
  for (let y = top; y <= bottom; y++) lines += `M${p(left, y)}L${p(right, y)}`;
  return {
    lines,
    tile: [p(5, 2), p(6, 2), p(6, 3), p(5, 3)].join(" "),
    middle: p(5.5, 2.5),
    marks: [0, 1, 2, 3, 4].flatMap((y) =>
      [0, 1, 2, 3, 4, 5, 6, 7, 8]
        .filter((x) => x !== 5 || y !== 3)
        .map((x) => p(x, y)),
    ),
  };
}
