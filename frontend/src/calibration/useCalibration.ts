import { useState, useMemo, useEffect } from "react";
import type {
  Cal,
  GridInspection,
  BirdProjection,
  Video,
  Result,
} from "../types";
import { recordingCal, type EditorState } from "../library/recording";
import type { DriveMaskData } from "./DriveMask";
import { useTrackGrid } from "./useTrackGrid";
import type { Mode } from "../replay/RacePlayer";

export function useCalibration(
  { draft, source: editor }: EditorState,
  v: Video,
  result: Result | null,
  start: number,
  mode: Mode,
  mapping: boolean,
) {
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
  const trackGrid = useTrackGrid(editor, v, cal, tiles, start, !mapping);
  const autoScale = mode === "scale" && trackGrid.state.kind !== "manual";
  const previewGrid = trackGrid.edits?.data;
  const updated = useMemo(
    () => JSON.stringify(cal) !== JSON.stringify(saved),
    [cal, saved],
  );
  const storeCalibration = (candidate: Cal) =>
    // The engine detects limits once and keeps limits that were drawn or cleared.
    editor.request<Cal>("/calibration?auto_limits=true", {
      method: "PUT",
      body: JSON.stringify(candidate),
    });
  const mappingNotice = (value: Cal) =>
    value.drive_mask?.outer.length
      ? "Track mapped. Check the outline in Track limits."
      : "Track mapped without limits. Draw a boundary in Track limits if needed.";
  useEffect(() => {
    if (!mapping || !calibrated || updated || result?.bird) return;
    const controller = new AbortController();
    setTrackBird(null);
    setMapFailed(false);
    const { signal } = controller;
    editor.request<BirdProjection>("/overhead", { signal })
      .then((view) => !signal.aborted && setTrackBird(view))
      .catch(() => !signal.aborted && setMapFailed(true));
    return () => controller.abort();
  }, [editor, saved, mapping, updated, result?.bird]);

  function commitCalibration(value: Cal) {
    setSaved(value);
    setCal(value);
  }
  async function saveTiming() {
    const { finish, finish_reference } = cal;
    const timing = await editor.request<NonNullable<Video["timing"]>>("/timing", {
      method: "PUT",
      body: JSON.stringify({ finish, finish_reference }),
    });
    commitCalibration({ ...saved, ...timing });
    return timing;
  }

  async function saveLimits(mask: DriveMaskData | null) {
    const value = await editor.request<Cal>("/calibration", {
      method: "PUT",
      body: JSON.stringify({ ...saved, drive_mask: mask }),
    });
    commitCalibration(value);
  }

  return {
    editor,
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
    saveTiming,
    saveLimits,
    commitCalibration,
    mappingNotice,
  };
}
