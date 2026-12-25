import type { MouseEvent } from "react";
import type { Cal, GridInspection, Point, Video } from "../types";

type ImageSize = Pick<Video, "width" | "height">;
type Coordinate = readonly [number, number, ...unknown[]];

// Moving by the pointer delta keeps a mark under the same part of the finger.
export function dragPosition(
  origin: Point,
  dx: number,
  dy: number,
  displayed: ImageSize,
  video: ImageSize,
): Point {
  const axis = (value: number, delta: number, length: number, pixels: number) =>
    Math.max(0, Math.min(pixels - 1, value + (delta * pixels) / length));
  return [
    axis(origin[0], dx, displayed.width, video.width),
    axis(origin[1], dy, displayed.height, video.height),
  ];
}

// Pointer position in the user units of the SVG element handling the event.
export function svgPoint(event: MouseEvent): Point | undefined {
  const target = event.currentTarget;
  const matrix = target instanceof SVGGraphicsElement && target.getScreenCTM();
  if (!matrix) return;
  const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
  return [p.x, p.y];
}

export function cornersOf(marks: Coordinate[]): Point[] {
  return marks.slice(0, 4).map(([x, y]) => [x, y]);
}

export function moveIssue(marks: Coordinate[], index: number, [x, y]: Point) {
  if (marks.some(([a, b], i) => i !== index && Math.hypot(x - a, y - b) < 1))
    return "That spot already has a mark. Choose another intersection.";
  if (index > 3) return "";
  const corners = cornersOf(marks);
  corners[index] = [x, y];
  const turns = corners.map(([a, b], i) => {
    const [c, d] = corners[(i + 1) % 4];
    const [e, f] = corners[(i + 2) % 4];
    return (c - a) * (f - b) - (d - b) * (e - a);
  });
  return turns.every((t) => t * turns[0] > 0) &&
    Math.abs(turns[0] + turns[2]) >= 8
    ? ""
    : "Keep the four corners in order around the rectangle.";
}

export function withMarks(cal: Cal, marks: GridInspection["points"]): Cal {
  return {
    ...cal,
    points: cornersOf(marks),
    tile_points: marks,
    use_grid: false,
  };
}
