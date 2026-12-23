import { useLayoutEffect, useRef } from "react";
import { readReport } from "./useReportRefresh";
import type { Cal, Result, Video } from "../types";
import { completedLimits, type EditorSource } from "../library/recording";
import type { useCalibration } from "./useCalibration";

async function checkLimits(
  editor: EditorSource,
  video: Video,
  saved: Cal,
  signal: AbortSignal,
) {
  const value = await editor.request<Cal | null>("/calibration/backfill-limits", {
    method: "POST",
    body: JSON.stringify(saved),
    signal,
  });
  if (value || signal.aborted) return value;
  // Another open may have finished after we read the recording. Reconcile once.
  return completedLimits(video, saved, await editor.metadata(signal));
}

// Older recordings get one automatic check. A manually cleared outline is final.
export function useBackfillLimits(
  video: Video,
  calibration: ReturnType<typeof useCalibration>,
  result: Result | null,
  acceptReport: (next: Result | null) => void,
  blocked: boolean,
) {
  const { editor, saved, cal, updated, setSaved, setCal } = calibration;
  // Editing suspends delivery. Reset can reuse the same check, even if the server
  // already committed its outline while we were waiting for updated results.
  const check = useRef<{
    promise: Promise<Cal | null>;
    controller: AbortController;
  } | null>(null);
  useLayoutEffect(() => {
    return () => {
      check.current?.controller.abort();
      check.current = null;
    };
  }, [editor, video, saved]);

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
          promise: checkLimits(editor, video, saved, request.signal),
        };
      }
      const value = await check.current.promise;
      if (!value || signal.aborted) return;

      // Finish the optional read before updating saved, which disposes this effect.
      const refreshed =
        result && value.drive_mask?.outer.length
          ? await readReport(editor, signal)
          : undefined;
      if (signal.aborted) return;
      setSaved((prior) => (prior === saved ? value : prior));
      setCal((prior) => (prior === cal ? value : prior));
      if (refreshed !== undefined) acceptReport(refreshed);
    }
    // This is optional. A failed check must not lock or reset the editor.
    void backfill().catch(() => {});
    return () => controller.abort();
  }, [editor, video, blocked, saved, cal, updated, result, setSaved, setCal, acceptReport]);
}
