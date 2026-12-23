import { useCallback, useState } from "react";
import type { EditorSource } from "../library/recording";
import type { Result } from "../types";

// A read failure after a successful save must never trigger another write.
export function readReport(editor: EditorSource, signal?: AbortSignal) {
  return editor.report(signal).catch(() => null);
}

export function useReportRefresh(editor: EditorSource, initial: Result | null) {
  const [{ result, stale }, setReport] = useState({ result: initial, stale: false });
  const acceptReport = useCallback((next: Result | null) => {
    // Keep the editing baseline on failure. Ignore reads superseded by a rename or job.
    setReport((prior) =>
      prior.result === result ? { result: next ?? result, stale: !next } : prior,
    );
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
    setReport({ result: next, stale: false });
  }

  return { result, stale, acceptReport, refreshReport, renameResult, completeReport };
}
