import { useCallback, useEffect, useLayoutEffect, useRef, useState, type PointerEvent } from "react";
import type { Point } from "./types";

type Stroke = PointerEvent<SVGSVGElement>;

// Capture belongs to one pointer on one still frame or Live preview.
export function useBoxDrag(
  scope: string | undefined,
  { width, height }: { width: number; height: number },
  bounds: "pixel" | "edge",
) {
  function point(e: Stroke): Point {
    const r = e.currentTarget.getBoundingClientRect();
    const inset = bounds === "pixel" ? 1 : 0;
    return [
      Math.max(0, Math.min(width - inset, (e.clientX - r.left) * width / r.width)),
      Math.max(0, Math.min(height - inset, (e.clientY - r.top) * height / r.height)),
    ];
  }

  const owner = useRef<{ id: number; origin: Point } | null>(null);
  const [drag, setDrag] = useState<[Point, Point]>();

  const cancel = useCallback(() => {
    owner.current = null;
    setDrag(undefined);
  }, []);
  useLayoutEffect(() => {
    if (owner.current) cancel();
  }, [scope, cancel]);
  useEffect(() => {
    window.addEventListener("blur", cancel);
    return () => window.removeEventListener("blur", cancel);
  }, [cancel]);

  function begin(e: Stroke) {
    if (!scope || owner.current || !e.isPrimary || e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const origin = point(e);
    owner.current = { id: e.pointerId, origin };
    setDrag([origin, origin]);
  }
  function move(e: Stroke) {
    if (owner.current?.id === e.pointerId) setDrag([owner.current.origin, point(e)]);
  }
  function end(e: Stroke): [Point, Point] | undefined {
    if (owner.current?.id !== e.pointerId) return;
    const { origin } = owner.current;
    cancel();
    return [origin, point(e)];
  }
  function interrupted(e: Stroke) {
    if (owner.current?.id !== e.pointerId) return false;
    cancel();
    return true;
  }
  return { point, drag, begin, move, end, cancel, interrupted };
}
