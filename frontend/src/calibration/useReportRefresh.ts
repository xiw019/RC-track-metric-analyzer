import { useCallback, useState } from "react";
import type { EditorSource } from "../library/recording";
import type { Result } from "../types";

// A read failure after a successful save must never trigger another write.
export function readReport(editor: EditorSource, signal?: AbortSignal) {
  return editor.report(signal).catch(() => null);
}

export function useReportRefresh(editor: EditorSource, initial: Result | null) {
  const [{ result, stale, revision }, setReport] = useState({
    result: initial, stale: false, revision: 0,
  });
  const acceptReport = useCallback((next: Result | null) => {
    // Keep the editing baseline on failure. Ignore reads superseded by a rename or job.
    setReport((prior) => {
      if (prior.result !== result) return prior;
      if (!next) return { ...prior, stale: true };
      return { result: next, stale: false, revision: prior.revision + 1 };
    });
  }, [result]);

  async function refreshReport() {
    if (!result) return null;
    const next = await readReport(editor);
    acceptReport(next);
    return next;
  }

  function renameResult(renamed: Result) {
    setReport((prior) => ({ ...prior, result: renamed }));
  }

  function completeReport(next: Result) {
    setReport((prior) => ({ result: next, stale: false, revision: prior.revision + 1 }));
  }

  return { result, stale, revision, acceptReport, refreshReport, renameResult, completeReport };
}
