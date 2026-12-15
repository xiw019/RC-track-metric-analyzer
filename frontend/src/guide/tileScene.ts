import type { Point } from "../types";

// Coordinates are in tiles, so the camera and map show the same physical points.
export const stage = { width: 440, height: 250 };

export function tilePoint(x: number, y: number, overhead = false): Point {
  if (overhead) return [60 + 40 * x, 10 + 40 * y];
  const depth = 1 / (1 + 0.11 * (5 - y));
  return [
    220 + ((x - 4) * 52 + (5 - y) * 8) * depth,
    12 + (40 * y + (x - 4) * 2) * depth,
  ];
}

export const crossing = tilePoint(4, 4);
export const misplaced = tilePoint(4.88, 3.34);

export function onCrossing([x, y]: Point) {
  return Math.hypot(x - crossing[0], y - crossing[1]) <= 15;
}

export function tileScene(overhead: boolean) {
  const p = (x: number, y: number) => tilePoint(x, y, overhead);
  const rect = (x: number, y: number, w: number, h: number) =>
    [p(x, y), p(x + w, y), p(x + w, y + h), p(x, y + h)].join(" ");
  const lines = [
    ...Array.from({ length: 7 }, (_, i) => `M${p(i + 1, 0)}L${p(i + 1, 5)}`),
    ...Array.from({ length: 4 }, (_, i) => `M${p(0, i + 1)}L${p(8, i + 1)}`),
  ].join("");
  const edges = [
    `M${p(0.24, 3.4)} L${p(0.24, 1.75)}`,
    `C${p(0.24, -0.3)} ${p(3.1, -0.3)} ${p(3.38, 1.52)}`,
    `C${p(3.47, 2.23)} ${p(4.53, 2.23)} ${p(4.62, 1.52)}`,
    `C${p(4.9, -0.3)} ${p(7.76, -0.3)} ${p(7.76, 1.75)}`,
    `L${p(7.76, 3.4)} Q${p(7.76, 4.77)} ${p(6.4, 4.77)}`,
    `L${p(1.6, 4.77)} Q${p(0.24, 4.77)} ${p(0.24, 3.4)} Z`,
    `M${p(1.35, 3.22)} L${p(1.35, 1.8)}`,
    `C${p(1.35, 1.15)} ${p(2.2, 1.15)} ${p(2.3, 1.8)}`,
    `C${p(2.59, 3.64)} ${p(5.41, 3.64)} ${p(5.7, 1.8)}`,
    `C${p(5.8, 1.15)} ${p(6.65, 1.15)} ${p(6.65, 1.8)}`,
    `L${p(6.65, 3.22)} Q${p(6.65, 3.67)} ${p(6.2, 3.67)}`,
    `L${p(1.8, 3.67)} Q${p(1.35, 3.67)} ${p(1.35, 3.22)} Z`,
  ].join(" ");
  const marks = [
    [1, 1],
    [3, 1],
    [5, 1],
    [7, 1],
    [2, 2],
    [4, 2],
    [6, 2],
    [1, 3],
    [3, 3],
    [6, 3],
    [7, 3],
    [1, 4],
    [3, 4],
    [5, 4],
    [7, 4],
  ].map(([x, y]) => p(x, y));
  return {
    board: rect(0, 0, 8, 5),
    tile: rect(3, 4, 1, 1),
    lines,
    edges,
    marks,
    finish: rect(5.5, 3.67, 0.26, 1.1),
    green: p(5.45, 1.15),
    red: p(2.4, 4.28),
    left: p(3, 5),
    right: p(4, 5),
    target: p(4, 4),
  };
}
