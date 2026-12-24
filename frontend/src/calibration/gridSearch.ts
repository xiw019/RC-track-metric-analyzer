import type { Cal, GridInspection, Video } from "../types";

export type Detection = Pick<Cal, "points" | "width" | "height"> & {
  reference: number;
  tile_points: GridInspection["points"];
  inspection: GridInspection;
};

export type GridDialog = "review" | "edit";

export type GridSearch =
  | { kind: "manual"; message?: string; discarded?: boolean }
  | { kind: "searching"; frame: number; dotted?: boolean }
  | { kind: "ready"; found: Detection; dialog?: GridDialog };

export function initialGridSearch(
  video: Video,
  cal: Cal,
  tiles: boolean,
  start: number,
): GridSearch {
  if (
    video.calibration ||
    video.grid ||
    !tiles ||
    cal.points.length ||
    cal.tile_points?.length ||
    cal.finish.length === 1 ||
    cal.reference != null ||
    cal.width !== 0.5 ||
    cal.height !== 0.5
  )
    return { kind: "manual" };
  return { kind: "searching", frame: start };
}

// Use the latest timing marks, even if they changed during the search.
export function gridProposal(cal: Cal, found: Detection): Cal {
  return {
    ...cal,
    points: found.points,
    width: found.width,
    height: found.height,
    reference: found.reference,
    tile_points: found.tile_points,
    use_grid: false,
  };
}
