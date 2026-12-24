import { useCallback } from "react";
import { trackPending } from "../analysis/trackingJob";
import type { Job } from "../types";
import type { OpenEditor, ReportUpdate } from "../library/openRecording";
import {
  tracksVersion, type ReportConflict, type SavedSetup,
} from "../library/recording";

export function useReportRefresh(editor: OpenEditor, setReport: (update: ReportUpdate) => void) {
  const { source, setup, result, stale, revision } = editor;

  // Publish a saved setup and its measurements together. Keep the saved version
  // on a transient failure so retry never repeats the write.
  const refreshReport = useCallback(async (nextSetup: SavedSetup = setup, signal?: AbortSignal, receipt?: Job) => {
    const read = receipt || result;
    let next = read ? await source.refresh(receipt ? null : result, nextSetup, signal) : null;
    if (signal?.aborted) return null;
    if (receipt && next && typeof next !== "string") {
      trackPending(source.key, receipt.id, true);
      if (receipt.tracks_version && receipt.tracks_version !== next[tracksVersion]) next = "changed";
    }
    setReport((prior) => {
      if (prior.result !== result || prior.setup !== setup) return prior;
      if (!read) return { ...prior, setup: nextSetup };
      if (!next || typeof next === "string")
        return { ...prior, setup: nextSetup, stale: next ?? receipt ?? "failed" };
      return { setup: nextSetup, result: next, stale: null, revision: prior.revision + 1 };
    });
    return typeof next === "string" ? null : next;
  }, [source, setup, result, setReport]);

  async function renameResult(id: number, name: string) {
    if (!result) return;
    const version = await source.rename(result, id, name);
    setReport((prior) => {
      if (prior.result?.[tracksVersion] !== result[tracksVersion]) return prior;
      const cars = prior.result.cars.map((car) => car.id === id ? { ...car, name } : car);
      return { ...prior, result: { ...prior.result, cars, [tracksVersion]: version } };
    });
  }

  const invalidate = useCallback((issue: ReportConflict) => {
    setReport((prior) => prior.setup === setup ? { ...prior, stale: issue } : prior);
  }, [setReport, setup]);

  return { setup, result, stale, revision, refreshReport, renameResult, invalidate };
}
