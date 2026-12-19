import type { MouseEvent } from "react";
import type { Track } from "./model";

export type Revision = Track["layouts"][number]["revisions"][number];
export type Outline = Pick<Revision, "outer" | "holes">;

export function extent(outer: number[][]) {
  const x = outer.map((p) => p[0]),
    y = outer.map((p) => p[1]);
  const left = Math.min(...x),
    top = Math.min(...y);
  const width = Math.max(...x) - left,
    height = Math.max(...y) - top;
  const span = Math.max(width, height, 0.01),
    pad = span * 0.08;
  return {
    left,
    top,
    width,
    height,
    span,
    box: [left - pad, top - pad, width + 2 * pad, height + 2 * pad].join(" "),
  };
}

export function metricPoint(event: MouseEvent<SVGSVGElement>) {
  const matrix = event.currentTarget.getScreenCTM();
  if (!matrix) return;
  const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(
    matrix.inverse(),
  );
  return [p.x, p.y];
}

export function Boundary({ outline }: { outline: Outline }) {
  return (
    <path
      d={[outline.outer, ...outline.holes]
        .map((ring) => "M" + ring.map((p) => p.join(" ")).join("L") + "Z")
        .join(" ")}
      fill="var(--accent-tint)"
      stroke="var(--grid-mark)"
      fillRule="evenodd"
      vectorEffect="non-scaling-stroke"
    />
  );
}

export function TrackMap({ revision }: { revision: Revision }) {
  return (
    <svg
      role="img"
      aria-label="Track limits"
      viewBox={extent(revision.outer).box}
    >
      <Boundary outline={revision} />
    </svg>
  );
}
