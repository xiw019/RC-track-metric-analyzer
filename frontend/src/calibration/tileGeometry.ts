import type { Cal, Point, Video, GridInspection } from "../types";
export type Tie = [number, number, number, number];
export type Entry = [number, number, string, string];
const cross = (a: Point, b: Point, c: Point) =>
  (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);

// A monotone-chain hull measures pixel coverage even when the floor is oblique.
function hullArea(points: Point[]) {
  const sorted = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  function half(list: Point[]) {
    const run: Point[] = [];
    for (const p of list) {
      while (
        run.length > 1 &&
        cross(run[run.length - 2], run[run.length - 1], p) <= 0
      )
        run.pop();
      run.push(p);
    }
    return run.slice(0, -1);
  }
  const hull = [...half(sorted), ...half(sorted.reverse())];
  return (
    Math.abs(
      hull.reduce(
        (total, p, i) => total + cross([0, 0], p, hull[(i + 1) % hull.length]),
        0,
      ),
    ) / 2
  );
}

// Unit-square-to-image homography. Find tile indices by solving the inverse
// at the clicked pixel. Keep the measured pixel independent of the guide.
export function tileMap(cal: Cal, video: Video) {
  const p = cal.points,
    cols = 2 * cal.width,
    rows = 2 * cal.height;
  if (
    p.length !== 4 ||
    ![cols, rows].every((n) => Number.isSafeInteger(n) && n > 0 && n <= 1000) ||
    !p.every(
      ([u, v]) => u >= 0 && v >= 0 && u < video.width && v < video.height,
    )
  )
    return null;
  const turns = p.map((q, i) => cross(q, p[(i + 1) % 4], p[(i + 2) % 4]));
  if (!turns.every((n) => n * turns[0] > 0) || hullArea(p) < 4) return null;
  const [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = p;
  const a = x1 - x2,
    b = x3 - x2,
    c = x0 - x1 + x2 - x3;
  const d = y1 - y2,
    e = y3 - y2,
    f = y0 - y1 + y2 - y3;
  const g = (c * e - b * f) / (a * e - b * d),
    h = (a * f - c * d) / (a * e - b * d);
  const xx = (x1 * (1 + g) - x0) / cols,
    xy = (x3 * (1 + h) - x0) / rows;
  const yx = (y1 * (1 + g) - y0) / cols,
    yy = (y3 * (1 + h) - y0) / rows;
  const zx = g / cols,
    zy = h / rows;
  function infer(x: number, y: number): Point | null {
    const A = xx - x * zx,
      B = xy - x * zy,
      C = yx - y * zx,
      D = yy - y * zy;
    const det = A * D - B * C;
    if (Math.abs(det) < 1e-9) return null;
    const col = ((x - x0) * D - (y - y0) * B) / det;
    const row = ((y - y0) * A - (x - x0) * C) / det;
    if (!Number.isFinite(col + row) || 1 + zx * col + zy * row <= 0)
      return null;
    return [Math.round(col), Math.round(row)];
  }
  function homogeneous(col: number, row: number) {
    return [
      x0 + xx * col + xy * row,
      y0 + yx * col + yy * row,
      1 + zx * col + zy * row,
    ];
  }
  // Clip each line on the camera-facing side of the vanishing line.
  function segment(p: number[], q: number[]) {
    const near = 0.01;
    if (p[2] < near && q[2] < near) return "";
    if (p[2] < near) [p, q] = [q, p];
    if (q[2] < near)
      q = q.map((v, i) => v + ((p[i] - v) * (near - q[2])) / (p[2] - q[2]));
    return (
      "M" +
      p[0] / p[2] +
      "," +
      p[1] / p[2] +
      "L" +
      q[0] / q[2] +
      "," +
      q[1] / q[2]
    );
  }
  let lines = "";
  const margin = 16;
  for (
    let x = -margin;
    x <= cols + margin;
    x += Math.max(1, Math.ceil(cols / 96))
  )
    lines += segment(homogeneous(x, -margin), homogeneous(x, rows + margin));
  for (
    let y = -margin;
    y <= rows + margin;
    y += Math.max(1, Math.ceil(rows / 96))
  )
    lines += segment(homogeneous(-margin, y), homogeneous(cols + margin, y));
  const base: Entry[] = p.map(([u, v], i) => [
    u,
    v,
    String(i === 1 || i === 2 ? cols : 0),
    String(i >= 2 ? rows : 0),
  ]);
  return { base, lines, infer };
}
export function checkRows(rows: Entry[], video: Video) {
  const ties: Tie[] = [],
    seen = new Map<string, number>();
  const problem = (error: string) => ({ ties, error });
  for (const [i, [u, v, x, y]] of rows.entries()) {
    if (
      ![x, y].every((n) => /^-?\d+$/.test(n) && Number.isSafeInteger(Number(n)))
    )
      return problem("Enter whole tile numbers for point " + (i + 1) + ".");
    if (Math.max(Math.abs(+x), Math.abs(+y)) > 1000)
      return problem(
        "Use coordinates between −1000 and 1000 for point " + (i + 1) + ".",
      );
    const key = Number(x) + "," + Number(y),
      prev = seen.get(key);
    if (prev !== undefined)
      return problem(
        "Points " +
          (prev + 1) +
          " and " +
          (i + 1) +
          " share a tile corner. Check X and Y.",
      );
    seen.set(key, i);
    if (ties.some(([a, b]) => Math.hypot(a - u, b - v) < 1))
      return problem(
        "Point " + (i + 1) + " overlaps another mark. Move or remove it.",
      );
    ties.push([u, v, Number(x), Number(y)]);
  }
  if (rows.length < 12) {
    const n = 12 - rows.length;
    return problem(
      "Mark " +
        n +
        " more intersection" +
        (n === 1 ? "" : "s") +
        " across the track.",
    );
  }
  if (rows.length > 96) return problem("Keep up to 96 points.");
  for (const axis of [2, 3]) {
    const values = ties.map((t) => t[axis]);
    if (
      new Set(values).size < 3 ||
      Math.max(...values) - Math.min(...values) < 3
    )
      return problem(
        axis === 2
          ? "Mark at least 3 columns spanning 3 tiles or more."
          : "Mark at least 3 rows spanning 3 tiles or more.",
      );
  }
  if (
    hullArea(ties.map(([x, y]) => [x, y])) <
    0.02 * video.width * video.height
  )
    return problem(
      "Spread points farther apart to cover at least 2% of the frame.",
    );
  if (hullArea(ties.map(([, , x, y]) => [x, y])) < 6)
    return problem("Mark a wider area, covering at least six tiles.");
  return { ties, error: "" };
}
// For recordings with a preset, choose a wide rectangle whose four corners
// are real measurements. Other saved points are not sent to the detector.
export function seedFromGrid(grid: GridInspection, cal: Cal): Cal {
  const accepted = grid.points.filter((_, i) => !grid.rejected.includes(i));
  const byIndex = new Map(accepted.map((p) => [p[2] + "," + p[3], p]));
  let score = 0,
    seed: Cal | null = null;
  for (const a of accepted)
    for (const c of accepted) {
      const w = c[2] - a[2],
        h = c[3] - a[3];
      if (w < 2 || h < 2) continue;
      const b = byIndex.get(c[2] + "," + a[3]),
        d = byIndex.get(a[2] + "," + c[3]);
      if (!b || !d) continue;
      const points: Point[] = [a, b, c, d].map((p) => [p[0], p[1]]);
      const quality =
        w *
        h *
        Math.sqrt(hullArea(points)) *
        Math.sqrt(Math.min(w, h) / Math.max(w, h));
      if (quality > score) {
        seed = {
          ...cal,
          points,
          width: w / 2,
          height: h / 2,
          reference: grid.reference,
          tile_points: null,
          use_grid: false,
        };
        score = quality;
      }
    }
  if (!seed)
    throw new Error(
      "No wide rectangle found. Turn off Track grid and mark four corners.",
    );
  return seed;
}
