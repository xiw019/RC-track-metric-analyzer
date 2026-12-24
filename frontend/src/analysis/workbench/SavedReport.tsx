import { useEffect, useState, type ReactNode } from "react";
import { ApiError } from "../../api";
import type { Source } from "../../activity/model";
import { fetchSavedSummary, type SavedSummary, type ReportOwner } from "../../library/recording";
import RunWorkbench from "./RunWorkbench";

type Props = {
  source: ReportOwner & { title: string };
  sources?: Source[];
  revision?: string;
  confirm?: ReactNode;
  readOnly?: boolean;
  onPublished?: () => void;
  refresh?: () => void;
  back: (refresh: boolean) => void;
};

export default function SavedReport({ source, sources, back, revision, confirm, readOnly, onPublished, refresh }: Props) {
  const { sessionId, runId, linkId } = source;
  const [replay, setReplay] = useState<SavedSummary>();
  const [error, setError] = useState<Error>();
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    fetchSavedSummary({ sessionId, runId, linkId }, signal, revision)
      .then((summary) => {
        if (signal.aborted) return;
        setReplay(summary);
        onPublished?.();
      })
      .catch((e: Error) => {
        if (!signal.aborted) setError(e);
      });
    return () => controller.abort();
  }, [sessionId, runId, linkId, revision, attempt]);

  function reload() {
    setReplay(undefined);
    setError(undefined);
    retry((n) => n + 1);
  }

  return (
    <RunWorkbench
      title={source.title}
      sources={sources}
      confirm={confirm}
      readOnly={readOnly}
      refresh={refresh ?? reload}
      source={{ kind: "report", linkId: source.linkId, replay }}
      back={() => back(!!error)}
    >
      {error ? (
        <div className="banner warn" role="alert">
          <span>{error.message || "Could not open analysis."}</span>
          {refresh && error instanceof ApiError && error.response.status === 409
            ? <button onClick={refresh}>Reload</button>
            : <button onClick={reload}>Retry</button>}
        </div>
      ) : (
        <p role="status">
          {!replay ? "Working…" : revision ? "Saved measurements" : "Original video unavailable. Saved measurements are read-only."}
          {replay?.damagedNames && <span>Some recording names could not be read. Lap times are unchanged.</span>}
          {replay && !replay.hasFinish && <> <span>No finish line is set. Lap times are unavailable.</span></>}
        </p>
      )}
    </RunWorkbench>
  );
}
