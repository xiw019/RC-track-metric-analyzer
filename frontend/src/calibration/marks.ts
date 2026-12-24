import type { Cal, Point } from "../types";

export const markTools = {
  scale: {
    key: "points",
    reference: "reference",
    names: ["Top left", "Top right", "Bottom right", "Bottom left"],
  },
  finish: {
    key: "finish",
    reference: "finish_reference",
    names: ["Point A", "Point B"],
  },
} as const;

type Tool = keyof typeof markTools;

// Changing the rectangle invalidates fitted tiles. Editing a finish does not.
export function replaceMarks(cal: Cal, tool: Tool, points: Point[]): Cal {
  if (tool === "finish") return { ...cal, finish: points };
  return { ...cal, points, use_grid: false, tile_points: null };
}

export function addMark(cal: Cal, tool: Tool, frame: number, point: Point) {
  const { key, reference, names } = markTools[tool];
  const points = cal[key].length === names.length ? [] : cal[key];
  const first = cal[reference] ?? 0;
  if (points.length && frame !== first) return { seek: first };
  const next = replaceMarks(cal, tool, [...points, point]);
  return { value: { ...next, [reference]: frame } };
}
