import type { BirdProjection, Point } from "../types";

type Rail = { x: number; y: number; vertical: boolean; inferred: boolean };
type Grid = { cols: number; rows: number; origin: Point; pitch: number };
export type Circuit = Grid & { rails: Rail[]; tiles: Point[] };

// A floor tile spans half a metre. Keep the same pixel origin as the telemetry.
export function circuitGrid(
  view: BirdProjection,
  outer?: Point[],
): Grid | undefined {
  const { fit, ppm, gridOrigin } = view;
  if (
    !outer ||
    outer.length < 3 ||
    !fit ||
    fit.method === "board" ||
    !(fit.used >= 16 && fit.rms_cm >= 0 && fit.rms_cm <= 5 && ppm >= 48)
  )
    return;
  const xs = outer.map((p) => p[0] * 2),
    ys = outer.map((p) => p[1] * 2);
  const left = Math.round(Math.min(...xs)),
    top = Math.round(Math.min(...ys));
  const cols = Math.round(Math.max(...xs)) - left,
    rows = Math.round(Math.max(...ys)) - top;
  if (!(cols >= 4 && rows >= 4 && cols * rows <= 900)) return;
  const pitch = ppm / 2;
  const origin: Point = [
    gridOrigin[0] + left * pitch,
    gridOrigin[1] + top * pitch,
  ];
  if (!origin.every(Number.isFinite) || !Number.isFinite(pitch)) return;
  return { cols, rows, origin, pitch };
}

const clamp = (n: number) => Math.max(0, Math.min(1, n));
export const resolution = 40;

// Sample perpendicular to each possible rail. White rails must be brighter
// than the adjacent floor, while red rails have a distinct colour signature.
function railEvidence(
  image: ImageData,
  x: number,
  y: number,
  vertical: boolean,
  redOnly = false,
) {
  const { data, width } = image;
  const start = 4 * resolution * ((y + 1) * width + x + 1);
  const along = 4 * (vertical ? width : 1),
    across = 4 * (vertical ? 1 : width);
  const light = (i: number) => Math.max(data[i], data[i + 1]);
  let total = 0;
  for (let t = 5; t <= 35; t += 2) {
    const center = start + t * along;
    const floor = Math.min(
      light(center - 19 * across),
      light(center + 19 * across),
    );
    let best = 0;
    for (let offset = -11; offset <= 11; offset++) {
      const i = center + offset * across;
      const red =
        clamp((data[i] - data[i + 1] - 12) / 28) *
        clamp((data[i] - data[i + 2] - 3) / 15);
      const value = light(i);
      const white =
        clamp((value - 138) / 64) * clamp((value - floor - 18) / 59);
      best = Math.max(best, red, redOnly ? 0 : white);
    }
    total += best;
  }
  return total / 16;
}

export function reconstruct(grid: Grid, image: ImageData): Circuit | undefined {
  const { cols, rows } = grid;
  const key = (x: number, y: number, vertical: boolean) =>
    2 * (y * (cols + 1) + x) + Number(vertical);
  const edges = new Map<number, Rail>();
  function add(x: number, y: number, vertical: boolean, inferred = false) {
    edges.set(key(x, y, vertical), { x, y, vertical, inferred });
  }
  function has(x: number, y: number, vertical: boolean) {
    return (
      x >= 0 &&
      y >= 0 &&
      x <= cols &&
      y <= rows &&
      edges.has(key(x, y, vertical))
    );
  }
  for (const vertical of [false, true]) {
    const length = vertical ? rows : cols;
    for (let line = 0; line <= (vertical ? cols : rows); line++) {
      const scores = Array.from({ length }, (_, i) =>
        railEvidence(image, vertical ? line : i, vertical ? i : line, vertical),
      );
      scores.forEach((s, i) => {
        if (
          s > 0.78 ||
          (s > 0.5 && scores[i - 1] > 0.78 && scores[i + 1] > 0.78)
        )
          add(vertical ? line : i, vertical ? i : line, vertical);
      });
    }
  }
  // A bright reflection can resemble a short spur from a straight rail.
  // Keep isolated vertical pieces with a red bend or a connection at both ends.
  for (const [id, { x, y, vertical }] of edges) {
    if (!vertical || has(x, y - 1, true) || has(x, y + 1, true)) continue;
    const cross = (j: number) => has(x - 1, j, false) || has(x, j, false);
    if (cross(y) && cross(y + 1)) continue;
    if (railEvidence(image, x, y, true, true) < 0.28) edges.delete(id);
  }
  // Complete only short gaps at the intersection of two long perimeter runs.
  for (const x of [0, cols])
    for (const y of [0, rows]) {
      const dx = x ? -1 : 1,
        dy = y ? -1 : 1;
      const h = (i: number) => x + dx * i - Number(x > 0);
      const v = (i: number) => y + dy * i - Number(y > 0);
      let a = 0,
        b = 0;
      while (a < cols && !has(h(a), y, false)) a++;
      while (b < rows && !has(x, v(b), true)) b++;
      // A stepped outline can put the last straight one tile further in.
      let side = x;
      if (a >= 2 && b > 3 && has(x + dx, v(1), true)) {
        side += dx;
        b = 1;
      }
      const inset = Math.abs(side - x);
      if (a <= inset || !b || a - inset + b > 3) continue;
      if (
        ![0, 1, 2].every(
          (i) => has(h(a + i), y, false) && has(side, v(b + i), true),
        )
      )
        continue;
      if (
        has(side, v(0), true) ||
        has(side + dx, v(0), true) ||
        has(h(inset), y + dy, false)
      )
        continue;
      for (let i = inset; i < a; i++) add(h(i), y, false, true);
      for (let i = 0; i < b; i++) add(side, v(i), true, true);
    }
  // Flood from outside. A broken perimeter must never produce a solid map.
  const outside = new Set<number>();
  const stack: Point[] = [[-1, -1]];
  const tile = (x: number, y: number) => (y + 1) * (cols + 2) + x + 1;
  while (stack.length) {
    const [x, y] = stack.pop()!;
    if (outside.has(tile(x, y))) continue;
    outside.add(tile(x, y));
    if (x >= 0 && !has(x, y, true)) stack.push([x - 1, y]);
    if (x < cols && !has(x + 1, y, true)) stack.push([x + 1, y]);
    if (y >= 0 && !has(x, y, false)) stack.push([x, y - 1]);
    if (y < rows && !has(x, y + 1, false)) stack.push([x, y + 1]);
  }
  const tiles: Point[] = [];
  for (let y = 0; y < rows; y++)
    for (let x = 0; x < cols; x++)
      if (!outside.has(tile(x, y))) tiles.push([x, y]);
  if (tiles.length < cols * rows * 0.55) return;
  const rails = [...edges.values()].filter(
    ({ x, y, vertical }) =>
      !outside.has(tile(x, y)) ||
      !outside.has(tile(vertical ? x - 1 : x, vertical ? y : y - 1)),
  );
  // Reject a perimeter alone or an implausibly dense lattice.
  if (rails.length < 2 * (cols + rows) + 4 || rails.length > tiles.length * 1.6)
    return;
  return { ...grid, tiles, rails };
}
