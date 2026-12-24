import { useLayoutEffect, useRef } from "react";
import type { Video } from "../types";
import type { EditorReport, ReportRefresh, SavedSetup } from "../library/recording";
import type { useCalibration } from "./useCalibration";

// Older recordings get one automatic check. A manually cleared outline is final.
export function useBackfillLimits(
  video: Video,
  calibration: ReturnType<typeof useCalibration>,
  result: EditorReport | null,
  acceptReport: (next: ReportRefresh) => void,
  blocked: boolean,
) {
  const { editor, setup, saved, cal, updated, setSetup, setCal } = calibration;
  // Editing suspends delivery. Reset can reuse the same check, even if the server
  // already committed its outline while we were waiting for updated results.
  const check = useRef<{
    promise: Promise<SavedSetup | null>;
    controller: AbortController;
  } | null>(null);
  useLayoutEffect(() => {
    return () => {
      check.current?.controller.abort();
      check.current = null;
    };
  }, [editor, video, setup]);

  useLayoutEffect(() => {
    if (
      blocked ||
      updated ||
      !saved.points.length ||
      saved.limits_checked ||
      saved.drive_mask
    )
      return;

    const controller = new AbortController();
    const { signal } = controller;
    async function backfill() {
      // Strict Mode can dispose the first effect before the request starts.
      await Promise.resolve();
      if (signal.aborted) return;
      if (!check.current) {
        const request = new AbortController();
        check.current = {
          controller: request,
          promise: editor.checkLimits(video, setup, request.signal),
        };
      }
      const value = await check.current.promise;
      if (!value || signal.aborted) return;

      // Finish the optional read before updating saved, which disposes this effect.
      const refreshed =
        result && value.data.drive_mask?.outer.length
          ? await editor.refresh(result, signal)
          : undefined;
      if (signal.aborted) return;
      setSetup((prior) => (prior === setup ? value : prior));
      setCal((prior) => (prior === cal ? value.data : prior));
      if (refreshed !== undefined) acceptReport(refreshed);
    }
    // This is optional. A failed check must not lock or reset the editor.
    void backfill().catch(() => {});
    return () => controller.abort();
  }, [editor, video, blocked, setup, saved, cal, updated, result, setSetup, setCal, acceptReport]);
}
