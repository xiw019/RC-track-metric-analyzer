import { useState, useMemo, useEffect } from "react";
import type {
  Cal,
  GridInspection,
  BirdProjection,
  Video,
} from "../types";
import { requestConflict, withoutLimits, type EditorState, type SavedSetup } from "../library/recording";
import { calibrationDraft } from "../library/drafts";
import type { DriveMaskData } from "./maskGeometry";
import type { useReportRefresh } from "./useReportRefresh";
import type { floorLine } from "./finishLine";
import { useTrackGrid } from "./useTrackGrid";
import type { Mode } from "../flow/navigation";

// A saved report already owns its projection. Otherwise wait for the first
// outline check to finish, then render the setup that it actually published.
export function useTrackPreview(
  editor: EditorState["source"],
  { setup, result, invalidateSetup }: ReturnType<typeof useReportRefresh>,
  enabled: boolean,
) {
  const [preview, setPreview] = useState<{ setup: SavedSetup; view: BirdProjection | null }>();
  useEffect(() => {
    if (!enabled || result?.bird) return;
    const controller = new AbortController();
    const { signal } = controller;
    editor.projection(setup, "/overhead", signal)
      .then((view) => !signal.aborted && setPreview({ setup, view }))
      .catch((error) => {
        if (signal.aborted) return;
        if (requestConflict(error) === "setup") invalidateSetup();
        else setPreview({ setup, view: null });
      });
    return () => controller.abort();
  }, [editor, setup, enabled, result?.bird, invalidateSetup]);
  return result?.bird ?? (preview?.setup === setup ? preview.view : undefined);
}

export function useCalibration(
  { draft, source: editor, video: original }: EditorState,
  { setup, refreshReport }: ReturnType<typeof useReportRefresh>,
  start: number,
  mode: Mode,
  mapping: boolean,
) {
  const [adjusting, setAdjusting] = useState(false);

  const [inspection, setInspection] = useState<GridInspection | null>(null);
  const [tiles, setTiles] = useState(
    () =>
      draft?.tiles ??
      (!original.calibration ||
        [original.calibration.width, original.calibration.height].every((n) =>
          Number.isInteger(n * 2),
        )),
  );
  const saved = setup.data;
  // Only unsaved changes override the setup published with the report.
  const [edits, setEdits] = useState(() => calibrationDraft(draft?.cal, saved));
  const cal = edits ?? saved;
  const calibrated = !!saved.points.length;
  const [lens, setLens] = useState(original.lens);
  const video = useMemo(() => ({
    ...original, lens, calibration: calibrated ? saved : null,
    timing: calibrated ? null : { finish: saved.finish, finish_reference: saved.finish_reference },
  }), [original, lens, calibrated, saved]);
  const trackGrid = useTrackGrid(editor, video, cal, tiles, start, !mapping);
  const autoScale = mode === "scale" && trackGrid.state.kind !== "manual";
  const previewGrid = trackGrid.edits?.data;
  const updated = !!edits;
  const mappingNotice = (value: Cal) =>
    value.drive_mask?.outer.length
      ? "Track mapped. Check the outline in Track limits."
      : "Track mapped without limits. Draw a boundary in Track limits if needed.";

  async function commitCalibration(next: SavedSetup) {
    const refreshed = await refreshReport(next);
    setEdits(undefined);
    return { data: next.data, refreshed };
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
    return commitCalibration({ data: { ...saved, ...timing }, version });
  }

  async function saveLens(file: File | null, updating: () => void) {
    const body = new FormData();
    if (file) body.append("file", file);
    const { data: lens, version } = await editor.saveSetup<Video["lens"]>(setup, "/lens",
      file ? { method: "POST", body } : { method: "DELETE" },
    );
    const current = withoutLimits(saved);
    updating();
    await refreshReport({ data: current, version });
    setLens(lens);
    if (edits) setEdits(calibrationDraft(withoutLimits(edits), current));
    trackGrid.manual();
  }

  return {
    editor,
    video,
    saved,
    cal,
    tiles,
    setTiles,
    setCal: (next: Cal) => setEdits(calibrationDraft(next, saved)),
    setup,
    refreshReport,
    trackGrid,
    autoScale,
    previewGrid,
    calibrated,
    updated,
    canUseMap: calibrated && !updated,
    lineOnly: mode === "finish" && !calibrated && !cal.points.length,
    hasLine: saved.finish.length === 2,
    adjusting,
    setAdjusting,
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
