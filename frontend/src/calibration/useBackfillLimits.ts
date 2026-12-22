import { useLayoutEffect, useRef } from "react";
import type { Dispatch, SetStateAction } from "react";
import { api } from "../api";
import type { Cal, Result } from "../types";
import type { useCalibration } from "./useCalibration";

// Older recordings get one automatic check. A manually cleared outline is final.
export function useBackfillLimits(
  base: string,
  calibration: ReturnType<typeof useCalibration>,
  result: Result | null,
  setResult: Dispatch<SetStateAction<Result | null>>,
  blocked: boolean,
) {
  const { saved, cal, updated, setSaved, setCal } = calibration;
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
  }, [base, saved]);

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
          promise: api<Cal | null>(base + "/calibration/backfill-limits", {
            method: "POST",
            body: JSON.stringify(saved),
            signal: request.signal,
          }),
        };
      }
      const value = await check.current.promise;
      if (!value || signal.aborted) return;

      // Finish the optional read before updating saved, which disposes this effect.
      const refreshed =
        result && value.drive_mask?.outer.length
          ? await api<Result>(base + "/results", { signal }).catch(() => null)
          : null;
      if (signal.aborted) return;
      setSaved((prior) => (prior === saved ? value : prior));
      setCal((prior) => (prior === cal ? value : prior));
      if (refreshed)
        setResult((prior) => (prior === result ? refreshed : prior));
    }
    // This is optional. A failed check must not lock or reset the editor.
    void backfill().catch(() => {});
    return () => controller.abort();
  }, [base, blocked, saved, cal, updated, result, setSaved, setCal, setResult]);
}
