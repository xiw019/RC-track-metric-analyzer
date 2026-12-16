import { useEffect, useState, useId } from "react";
import type { BirdProjection, Cal, GridInspection, Video } from "../types";
import { api } from "../api";
import { useGridEdits } from "./useGridEdits";

// Fit the saved points, including corrections, rather than running detection again.
export function useVerifiedGrid(video: Video, saved: Cal, enabled: boolean) {
  const [fit, setFit] = useState<{ saved: Cal; data: GridInspection }>();
  useEffect(() => {
    if (!enabled || !saved.tile_points?.length || saved.use_grid) return;
    const controller = new AbortController();
    api<GridInspection>("/videos/" + video.id + "/calibration/inspect", {
      method: "POST",
      body: JSON.stringify(saved),
      signal: controller.signal,
    })
      .then((data) => {
        if (!controller.signal.aborted) setFit({ saved, data });
      })
      .catch(() => {
        if (!controller.signal.aborted) setFit(undefined);
      });
    return () => controller.abort();
  }, [video.id, saved, enabled]);
  return useGridEdits(
    video,
    saved,
    enabled && fit?.saved === saved ? fit.data : undefined,
  );
}

export function FloorGrid({ view }: { view: BirdProjection }) {
  const key = useId();
  const step = view.ppm / 2;
  if (!(step >= view.width / 100) || !view.gridOrigin?.every(Number.isFinite))
    return null;
  return (
    <svg
      viewBox={"0 0 " + view.width + " " + view.height}
      aria-hidden="true"
      className="rcp-grid"
    >
      <defs>
        <pattern
          id={key}
          width={step}
          height={step}
          x={view.gridOrigin[0]}
          y={view.gridOrigin[1]}
          patternUnits="userSpaceOnUse"
        >
          <rect
            width={step}
            height={step}
            stroke="#f3f0df"
            opacity=".48"
            fill="none"
            strokeWidth={view.width / 700}
          />
        </pattern>
      </defs>
      <rect width="100%" height="100%" fill={"url(#" + key + ")"} />
    </svg>
  );
}
