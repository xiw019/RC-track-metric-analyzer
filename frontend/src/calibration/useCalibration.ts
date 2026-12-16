import { useState, useMemo, useEffect } from "react";
import type {
  Cal,
  GridInspection,
  BirdProjection,
  Video,
  Result,
} from "../types";
import { recordingCal, type EditorState } from "../library/recording";
import { useTrackGrid } from "./useTrackGrid";
import type { Mode } from "../replay/RacePlayer";
import { api } from "../api";

export function useCalibration(
  { draft }: EditorState,
  v: Video,
  result: Result | null,
  start: number,
  mode: Mode,
  mapping: boolean,
) {
  const base = "/videos/" + v.id;
  const [adjusting, setAdjusting] = useState(false);
  const [trackBird, setTrackBird] = useState<BirdProjection | null>(null);
  const [mapFailed, setMapFailed] = useState(false);

  const [inspection, setInspection] = useState<GridInspection | null>(null);
  const [tiles, setTiles] = useState(
    () =>
      draft?.tiles ??
      (!v.calibration ||
        [v.calibration.width, v.calibration.height].every((n) =>
          Number.isInteger(n * 2),
        )),
  );
  const [saved, setSaved] = useState(() => recordingCal(v)),
    [cal, setCal] = useState(draft?.cal ?? saved);
  const calibrated = !!saved.points.length;
  const trackGrid = useTrackGrid(v, cal, tiles, start, !mapping);
  const autoScale = mode === "scale" && trackGrid.state.kind !== "manual";
  const previewGrid = trackGrid.edits?.data;
  const updated = useMemo(
    () => JSON.stringify(cal) !== JSON.stringify(saved),
    [cal, saved],
  );
  const storeCalibration = (candidate: Cal) =>
    api<Cal>(
      // The engine detects limits once and keeps limits that were drawn or cleared.
      base + "/calibration?auto_limits=true",
      {
        method: "PUT",
        body: JSON.stringify(candidate),
      },
    );
  const mappingNotice = (value: Cal) =>
    value.drive_mask?.outer.length
      ? "Track mapped. Check the outline in Track limits."
      : "Track mapped without limits. Draw a boundary in Track limits if needed.";
  useEffect(() => {
    if (!mapping || !calibrated || updated || result?.bird) return;
    let live = true;
    setTrackBird(null);
    setMapFailed(false);
    api<BirdProjection>(base + "/overhead")
      .then((view) => live && setTrackBird(view))
      .catch(() => live && setMapFailed(true));
    return () => {
      live = false;
    };
  }, [saved, mapping, updated, result?.bird]);

  function commitCalibration(value: Cal) {
    setSaved(value);
    setCal(value);
  }
  return {
    saved,
    cal,
    tiles,
    setTiles,
    setCal,
    setSaved,
    trackGrid,
    autoScale,
    previewGrid,
    calibrated,
    updated,
    adjusting,
    setAdjusting,
    trackBird,
    mapFailed,
    inspection,
    setInspection,
    storeCalibration,
    commitCalibration,
    mappingNotice,
  };
}
