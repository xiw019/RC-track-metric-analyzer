import { useEffect, useRef, useState } from "react";

// The camera uses its last visible width for pointer coordinates. The map
// suspends drawing at zero width and chart axes need a minimum plot width.
export function useViewWidth<T extends HTMLElement = HTMLDivElement>(
  { initial = 0, min = 0, ignoreZero = false } = {},
) {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(initial);
  useEffect(() => {
    const observer = new ResizeObserver(([{ contentRect }]) => {
      if (contentRect.width || !ignoreZero) setWidth(Math.max(min, contentRect.width));
    });
    observer.observe(ref.current!);
    return () => observer.disconnect();
  }, [min, ignoreZero]);
  return [ref, width] as const;
}

export function useReplayScreen() {
  const root = useRef<HTMLElement>(null);
  const [full, setFull] = useState(false);
  const [theater, setTheater] = useState(false);
  useEffect(() => {
    const update = () => setFull(document.fullscreenElement === root.current);
    document.addEventListener("fullscreenchange", update);
    return () => document.removeEventListener("fullscreenchange", update);
  }, []);
  async function toggle() {
    if (theater) return setTheater(false);
    if (full) return document.exitFullscreen();
    try {
      await root.current?.requestFullscreen();
    } catch {
      setTheater(true);
    }
  }
  return { root, theater, expanded: full || theater, toggle };
}
