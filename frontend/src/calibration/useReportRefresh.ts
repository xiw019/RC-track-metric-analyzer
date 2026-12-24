import { useCallback, useState } from "react";
import { tracksVersion, type EditorReport, type EditorSource, type ReportRefresh } from "../library/recording";

export function useReportRefresh(editor: EditorSource, initial: EditorReport | null) {
  const [{ result, stale, revision }, setReport] = useState({
    result: initial, stale: null as "failed" | "changed" | null, revision: 0,
  });
  const acceptReport = useCallback((next: ReportRefresh) => {
    // Ignore reads superseded by a rename or job. Keep the editing baseline on failure.
    setReport((prior) => {
      if (prior.result !== result) return prior;
      if (!next || next === "changed") return { ...prior, stale: next ?? "failed" };
      return { result: next, stale: null, revision: prior.revision + 1 };
    });
  }, [result]);

  async function refreshReport() {
    if (!result) return null;
    const next = await editor.refresh(result);
    acceptReport(next);
    return next === "changed" ? null : next;
  }

  async function renameResult(id: number, name: string) {
    if (!result) return;
    const version = await editor.rename(result, id, name);
    setReport((prior) => {
      if (prior.result?.[tracksVersion] !== result[tracksVersion]) return prior;
      const cars = prior.result.cars.map((car) => car.id === id ? { ...car, name } : car);
      return { ...prior, result: { ...prior.result, cars, [tracksVersion]: version } };
    });
  }

  function completeReport(next: EditorReport) {
    setReport((prior) => ({ result: next, stale: null, revision: prior.revision + 1 }));
  }

  return { result, stale, revision, acceptReport, refreshReport, renameResult, completeReport };
}
