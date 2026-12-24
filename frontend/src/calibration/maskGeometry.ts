import type { Cal, Point } from "../types";

export type DriveMaskData = NonNullable<Cal["drive_mask"]>;

const turn = (a: Point, b: Point, c: Point) =>
  (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);

function crosses(a: Point, b: Point, c: Point, d: Point) {
  for (const i of [0, 1]) {
    if (Math.max(a[i], b[i]) < Math.min(c[i], d[i]) ||
        Math.max(c[i], d[i]) < Math.min(a[i], b[i])) return false;
  }
  return turn(a, b, c) * turn(a, b, d) <= 0 && turn(c, d, a) * turn(c, d, b) <= 0;
}

function inside(point: Point, ring: Point[]) {
  const [x, y] = point;
  let hit = false;
  for (const [i, a] of ring.entries()) {
    const b = ring[(i + 1) % ring.length];
    if (crosses(a, b, point, point)) return false;
    if (a[1] > y !== b[1] > y && x < a[0] + ((y - a[1]) * (b[0] - a[0])) / (b[1] - a[1]))
      hit = !hit;
  }
  return hit;
}

// One strictly interior point plus no boundary contacts covers concave exclusions.
function pathIssue(points: Point[], closed: boolean, boundary?: Point[]) {
  const n = points.length;
  if (points.some(([x, y]) => !(Math.abs(x) <= 1e5 && Math.abs(y) <= 1e5)))
    return "Choose a point within the map.";
  if (closed && n < 3) return "Choose points that enclose an area.";
  if (boundary && !inside(points[0], boundary)) return "Keep exclusions inside the outer boundary.";
  const edges = closed ? n : n - 1;
  let area = 0;
  for (let i = 0; i < edges; i++) {
    const a = points[i], b = points[(i + 1) % n], prev = points[(i + n - 1) % n];
    if (a[0] === b[0] && a[1] === b[1]) return "Mark distinct points around an area.";
    if ((closed || i > 0) && turn(prev, a, b) === 0 &&
        (prev[0] - a[0]) * (b[0] - a[0]) + (prev[1] - a[1]) * (b[1] - a[1]) > 0)
      return "Edges cannot double back.";
    for (let j = i + 2; j < edges; j++) {
      if (closed && i === 0 && j === n - 1) continue;
      if (crosses(a, b, points[j], points[(j + 1) % n]))
        return "Edges cannot cross. Choose a different point.";
    }
    if (boundary?.some((p, j) => crosses(a, b, p, boundary[(j + 1) % boundary.length])))
      return "This edge crosses the outer boundary.";
    // OpenCV receives float32 coordinates and sums from the closing edge.
    area += Math.fround(prev[0]) * Math.fround(a[1]) - Math.fround(prev[1]) * Math.fround(a[0]);
  }
  if (closed && Math.abs(area) / 2 < 0.0001) return "Choose points that enclose an area.";
}

// Validate only proposed undo steps. Pointer previews never enter the history.
export function maskIssue({ outer, holes, draft = [] }: DriveMaskData & { draft?: Point[] }) {
  const paths = [outer, ...holes, draft];
  if (holes.length + Number(!!outer.length && !!draft.length) > 16 ||
      paths.some((path) => path.length > 128) ||
      paths.reduce((total, path) => total + path.length, 0) > 512)
    return "Point or area limit reached. Finish the shape or undo a point.";
  if (!outer.length && holes.length) return "Keep exclusions inside the outer boundary.";
  if (outer.length) {
    const issue = pathIssue(outer, true);
    if (issue) return issue;
  }
  for (const hole of holes) {
    const issue = pathIssue(hole, true, outer);
    if (issue) return issue;
  }
  if (draft.length) return pathIssue(draft, false, outer.length ? outer : undefined);
}
