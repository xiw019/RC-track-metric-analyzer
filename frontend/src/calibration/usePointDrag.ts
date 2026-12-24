import {
  useEffect,
  useRef,
  useState,
  type PointerEvent,
  type MouseEvent,
} from "react";
import type { Point, Video } from "../types";
import { dragPosition } from "./pointEdits";

type Stroke = PointerEvent<HTMLButtonElement | SVGCircleElement>;
type Move = (index: number, point: Point) => void;
type Grip = {
  id: number;
  index: number;
  origin: Point;
  plane: Element;
  start: Point;
  threshold: number;
};

// The preview stays local. One completed gesture creates one undo step.
export function usePointDrag(
  space: Pick<Video, "width" | "height"> | ((event: Stroke) => Point | null),
  move?: Move,
) {
  const grip = useRef<Grip | null>(null);
  const dragged = useRef(false);
  const [drag, setDrag] = useState<{ index: number; point: Point } | null>(null);
  function cancel() {
    grip.current = null;
    setDrag(null);
  }
  useEffect(() => {
    function escape(event: KeyboardEvent) {
      if (event.key !== "Escape" || !grip.current) return;
      event.preventDefault();
      event.stopPropagation();
      cancel();
    }
    window.addEventListener("keydown", escape, true);
    window.addEventListener("blur", cancel);
    return () => {
      window.removeEventListener("keydown", escape, true);
      window.removeEventListener("blur", cancel);
    };
  }, []);
  function position(event: Stroke, g: Grip) {
    const rect = g.plane.getBoundingClientRect();
    const dx = event.clientX - rect.left - g.start[0];
    const dy = event.clientY - rect.top - g.start[1];
    if (!rect.width || !rect.height || Math.hypot(dx, dy) < g.threshold) return;
    // A floor map may be letterboxed. Its own transform maps the pointer to metres.
    return typeof space === "function"
      ? space(event)
      : dragPosition(g.origin, dx, dy, rect, space);
  }
  function cancelPointer(event: Stroke) {
    if (event.pointerId === grip.current?.id) cancel();
  }
  function preview(g: Grip, point?: Point | null) {
    // Floor edits stay locked until release, even outside the image.
    if (!point && typeof space === "function") point = g.origin;
    setDrag(point ? { index: g.index, point } : null);
  }
  function track(event: Stroke) {
    const g = grip.current;
    if (!g || event.pointerId !== g.id) return;
    event.stopPropagation();
    const point = position(event, g);
    if (point) dragged.current = true;
    if (event.type === "pointermove") return preview(g, point);
    cancel();
    if (point) move?.(g.index, point);
  }
  function bind(index: number, x: number, y: number) {
    if (!move) return {};
    return {
      onPointerDown(event: Stroke) {
        event.stopPropagation();
        if (grip.current || event.button !== 0 || !event.isPrimary) return;
        dragged.current = false;
        const target = event.currentTarget;
        const plane = target instanceof SVGElement ? target.ownerSVGElement : target.parentElement;
        if (!plane) return;
        const rect = plane.getBoundingClientRect();
        target.setPointerCapture(event.pointerId);
        grip.current = {
          id: event.pointerId,
          index,
          plane,
          origin: [x, y],
          start: [event.clientX - rect.left, event.clientY - rect.top],
          threshold: event.pointerType === "touch" ? 4 : 2,
        };
        preview(grip.current);
      },
      onPointerMove: track,
      onPointerUp: track,
      onClickCapture(event: MouseEvent) {
        if (dragged.current && event.detail > 0) {
          event.stopPropagation();
          event.preventDefault();
        }
      },
      onLostPointerCapture: cancelPointer,
      onPointerCancel: cancelPointer,
    };
  }
  return { bind, drag };
}
