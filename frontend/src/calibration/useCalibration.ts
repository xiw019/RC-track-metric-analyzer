import { useState, useMemo, useEffect } from "react";
import type {
  Cal,
  GridInspection,
  BirdProjection,
  Video,
  Result,
} from "../types";
import { withoutLimits, type EditorState, type SavedSetup } from "../library/recording";
import type { DriveMaskData } from "./DriveMask";
import type { floorLine } from "./finishLine";
import { useTrackGrid } from "./useTrackGrid";
import type { Mode } from "../flow/navigation";

export function useCalibration(
  { draft, source: editor, setup: initial }: EditorState,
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
  const [setup, setSetup] = useState(initial);
  const saved = setup.data;
  const [cal, setCal] = useState(draft?.cal ?? saved);
  const calibrated = !!saved.points.length;
  const trackGrid = useTrackGrid(editor, v, cal, tiles, start, !mapping);
  const autoScale = mode === "scale" && trackGrid.state.kind !== "manual";
  const previewGrid = trackGrid.edits?.data;
  const updated = useMemo(
    () => JSON.stringify(cal) !== JSON.stringify(saved),
    [cal, saved],
  );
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

  function commitCalibration(next: SavedSetup) {
    setSetup(next);
    setCal(next.data);
    return next.data;
  }

  async function saveCalibration(path: string, body: unknown) {
    const next = await editor.saveSetup<Cal>(setup, path, {
      method: "PUT",
      body: JSON.stringify(body),
    });
    return commitCalibration(next);
  }

  async function saveTiming() {
    const { finish, finish_reference } = cal;
    const { data: timing, version } = await editor.saveSetup<NonNullable<Video["timing"]>>(setup, "/timing", {
      method: "PUT",
      body: JSON.stringify({ finish, finish_reference }),
    });
    commitCalibration({ data: { ...saved, ...timing }, version });
    return timing;
  }

  async function saveLens(file: File | null) {
    const body = new FormData();
    if (file) body.append("file", file);
    const { data: lens, version } = await editor.saveSetup<Video["lens"]>(setup, "/lens",
      file ? { method: "POST", body } : { method: "DELETE" },
    );
    const current = withoutLimits(saved);
    setSetup({ data: current, version });
    setCal(withoutLimits);
    return { ...v, lens, calibration: calibrated ? current : null };
  }

  return {
    editor,
    saved,
    cal,
    tiles,
    setTiles,
    setCal,
    setup,
    setSetup,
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
    storeCalibration: (candidate: Cal) => saveCalibration("/calibration?auto_limits=true", candidate),
    saveLimits: (mask: DriveMaskData | null) => saveCalibration("/calibration", { ...saved, drive_mask: mask }),
    saveFinish: (line: ReturnType<typeof floorLine>) => saveCalibration("/calibration/finish", line),
    saveTiming,
    saveLens,
    mappingNotice,
  };
}
