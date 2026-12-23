import { useCallback, useState } from "react";
import { fetchReport } from "../library/recording";
import type { Result } from "../types";

// A read failure after a successful save must never trigger another write.
export function readReport(sourceId: string, signal?: AbortSignal) {
  return fetchReport(sourceId, signal).catch(() => null);
}

export function useReportRefresh(sourceId: string, initial: Result | null) {
  const [{ result, stale }, setReport] = useState({ result: initial, stale: false });
  const acceptReport = useCallback((next: Result | null) => {
    // Keep the editing baseline on failure. Ignore reads superseded by a rename or job.
    setReport((prior) =>
      prior.result === result ? { result: next ?? result, stale: !next } : prior,
    );
  }, [result]);

  async function refreshReport() {
    if (!result) return null;
    const next = await readReport(sourceId);
    acceptReport(next);
    return next;
  }

  function renameResult(renamed: Result) {
    setReport((prior) => ({ ...prior, result: renamed }));
  }

  function completeReport(next: Result) {
    setReport({ result: next, stale: false });
  }

  return { result, stale, acceptReport, refreshReport, renameResult, completeReport };
}
