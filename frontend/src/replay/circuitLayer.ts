import type { BirdProjection, Point } from "../types";
import { circuitGrid, reconstruct, resolution, type Circuit, type CircuitView } from "./circuit";

export function generateCircuit(
  view: CircuitView & Pick<BirdProjection, "image">,
  outer: Point[] | undefined,
  image?: HTMLImageElement,
) {
  const grid = circuitGrid(view, outer);
  if (
    !grid ||
    !image ||
    image.getAttribute("src") !== view.image ||
    image.naturalWidth !== view.width ||
    image.naturalHeight !== view.height
  )
    return;
  const buffer = document.createElement("canvas");
  // One extra tile of padding lets edge samples fall outside the camera view.
  buffer.width = (grid.cols + 2) * resolution;
  buffer.height = (grid.rows + 2) * resolution;
  const ctx = buffer.getContext("2d");
  if (!ctx) return;
  const scale = resolution / grid.pitch;
  try {
    ctx.drawImage(
      image,
      resolution - grid.origin[0] * scale,
      resolution - grid.origin[1] * scale,
      view.width * scale,
      view.height * scale,
    );
    // Track limits in tile units close a layout that has no outer rail.
    const left = Math.round((grid.origin[0] - view.gridOrigin[0]) / grid.pitch),
      top = Math.round((grid.origin[1] - view.gridOrigin[1]) / grid.pitch);
    const limits = outer!.map(([x, y]): Point => [x * 2 - left, y * 2 - top]);
    return reconstruct(
      grid,
      ctx.getImageData(0, 0, buffer.width, buffer.height),
      limits,
    );
  } catch {
    // An unavailable or protected image still permits a trace only replay.
    return;
  }
}

type Arm = { dx: number; dy: number; inferred: boolean };
type Joint = { x: number; y: number; arms: Arm[] };

export function drawCircuit(ctx: CanvasRenderingContext2D, circuit: Circuit) {
  ctx.save();
  ctx.translate(...circuit.origin);
  ctx.scale(circuit.pitch, circuit.pitch);
  for (const [x, y] of circuit.tiles) {
    ctx.fillStyle = (x + y) % 2 ? "#273444" : "#2a3747";
    ctx.fillRect(x, y, 1.005, 1.005);
  }

  // Adjacent half rails meet at the midpoint. Bend only perpendicular pairs.
  const joints = new Map<number, Joint>();
  function arm(
    x: number,
    y: number,
    dx: number,
    dy: number,
    inferred: boolean,
  ) {
    const id = y * (circuit.cols + 1) + x;
    const joint = joints.get(id) ?? { x, y, arms: [] as Arm[] };
    joint.arms.push({ dx, dy, inferred });
    joints.set(id, joint);
  }
  for (const { x, y, vertical, inferred } of circuit.rails) {
    const dx = vertical ? 0 : 1,
      dy = 1 - dx;
    arm(x, y, dx, dy, inferred);
    arm(x + dx, y + dy, -dx, -dy, inferred);
  }
  const straight = new Path2D(),
    turns = new Path2D(),
    gaps = new Path2D();
  // Four edges surrounding a single tile at the end of a divider form
  // a curved island. Avoid drawing a circular lane through its centre.
  const at = (x: number, y: number) => joints.get(y * (circuit.cols + 1) + x);
  for (const { x, y, arms } of joints.values()) {
    if (arms.length !== 3 || arms.some((a) => a.inferred)) continue;
    const stem = arms.find(
      (a) => !arms.some((b) => a.dx === -b.dx && a.dy === -b.dy),
    );
    if (!stem) continue;
    const { dx, dy } = stem;
    for (const side of arms) {
      if (side === stem) continue;
      const sx = side.dx,
        sy = side.dy;
      const end = at(x + sx, y + sy);
      const base = at(x + dx, y + dy);
      const tip = at(x + dx + sx, y + dy + sy);
      if (
        !end ||
        !base ||
        !tip ||
        ![end, base, tip].every(
          (j) => j.arms.length === 2 && !j.arms.some((a) => a.inferred),
        )
      )
        continue;
      if (
        !end.arms.some((a) => a.dx === dx && a.dy === dy) ||
        !base.arms.some((a) => a.dx === sx && a.dy === sy)
      )
        continue;
      turns.moveTo(x, y);
      turns.quadraticCurveTo(end.x, end.y, tip.x, tip.y);
      turns.moveTo(base.x, base.y);
      turns.quadraticCurveTo(x, y, x - sx, y - sy);
      straight.moveTo(tip.x, tip.y);
      straight.lineTo(base.x, base.y);
      straight.moveTo(x, y);
      straight.lineTo(x - sx, y - sy);
      for (const joint of [end, base, tip]) joint.arms.length = 0;
      arms.length = 0;
      break;
    }
  }
  for (const { x, y, arms } of joints.values()) {
    if (arms.length === 1) {
      const a = arms[0],
        path = a.inferred ? gaps : straight;
      path.moveTo(x, y);
      path.lineTo(x + 0.5 * a.dx, y + 0.5 * a.dy);
    }
    for (let i = 0; i < arms.length; i++)
      for (let j = i + 1; j < arms.length; j++) {
        const a = arms[i],
          b = arms[j];
        const corner = a.dx * b.dx + a.dy * b.dy === 0;
        const path =
          a.inferred || b.inferred ? gaps : corner ? turns : straight;
        path.moveTo(x + 0.5 * a.dx, y + 0.5 * a.dy);
        path.quadraticCurveTo(x, y, x + 0.5 * b.dx, y + 0.5 * b.dy);
      }
  }
  ctx.lineCap = "round";
  ctx.lineWidth = 0.17;
  ctx.strokeStyle = "#96a6b9";
  ctx.stroke(straight);
  ctx.strokeStyle = "#dc6975";
  ctx.stroke(turns);
  ctx.lineWidth = 0.105;
  ctx.setLineDash([0.17, 0.15]);
  ctx.strokeStyle = "#efb460";
  ctx.stroke(gaps);
  ctx.restore();
}
