import { useLayoutEffect, useRef, useState } from "react";
import type { LimitsStatus } from "../analysis/engine";
import type { Video } from "../types";
import type { EditorSource, SavedSetup } from "../library/recording";
import type { useCalibration } from "./useCalibration";

// Keep the cleanup independent of the report refresh callback. It only owns
// the pending check for this camera setup, which can outlive a report.
function usePendingCheck(editor: EditorSource, video: Video, setup: SavedSetup) {
  const check = useRef<{
    promise: Promise<SavedSetup | null>;
    controller: AbortController;
  } | null>(null);
  useLayoutEffect(() => () => {
    check.current?.controller.abort();
    check.current = null;
  }, [editor, video, setup]);
  return check;
}

// Older recordings get one automatic check. A manually cleared outline is final.
export function useBackfillLimits(
  video: Video,
  calibration: ReturnType<typeof useCalibration>,
  blocked: boolean,
): LimitsStatus {
  const { editor, setup, saved, cal, calibrated, updated, refreshReport, setCal } = calibration;
  const [settled, setSettled] = useState<SavedSetup>();
  // Suspending delivery does not make the unchecked setup ready for analysis.
  const waiting = calibrated && !saved.limits_checked && !saved.drive_mask && settled !== setup;
  const canDeliver = waiting && !blocked && !updated;
  // Editing suspends delivery. Reset can reuse the same check, even if the server
  // already committed its outline while we were waiting for updated results.
  const check = usePendingCheck(editor, video, setup);

  useLayoutEffect(() => {
    if (!canDeliver) return;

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

      // Even an empty first outline advances the setup used by the report.
      await refreshReport(value, signal);
      if (!signal.aborted) setCal((prior) => (prior === cal ? value.data : prior));
    }
    // This is optional. A failed check must not lock or reset the editor.
    void backfill().catch(() => {}).finally(() => {
      if (!signal.aborted) setSettled(setup);
    });
    return () => controller.abort();
  }, [editor, video, canDeliver, setup, cal, refreshReport, setCal]);
  if (!waiting) return "ready";
  return updated ? "draft" : "checking";
}
