import { useCallback } from "react";
import type { OpenEditor, ReportUpdate } from "../library/openRecording";
import {
  tracksVersion, type EditorReport, type SavedSetup,
} from "../library/recording";

export function useReportRefresh(editor: OpenEditor, setReport: (update: ReportUpdate) => void) {
  const { source, setup, result, stale, revision } = editor;

  // Publish a saved setup and its measurements together. Keep the saved version
  // on a transient failure so retry never repeats the write.
  const refreshReport = useCallback(async (nextSetup: SavedSetup = setup, signal?: AbortSignal) => {
    const next = result ? await source.refresh(result, nextSetup, signal) : null;
    if (signal?.aborted) return null;
    setReport((prior) => {
      if (prior.result !== result || prior.setup !== setup) return prior;
      if (!result) return { ...prior, setup: nextSetup };
      if (!next || typeof next === "string")
        return { ...prior, setup: nextSetup, stale: next ?? "failed" };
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

  function completeReport(next: EditorReport) {
    setReport((prior) => ({ ...prior, result: next, stale: null, revision: prior.revision + 1 }));
  }

  const invalidateSetup = useCallback(() => {
    setReport((prior) => prior.setup === setup ? { ...prior, stale: "setup" } : prior);
  }, [setReport, setup]);

  return { setup, result, stale, revision, refreshReport, renameResult, completeReport, invalidateSetup };
}
