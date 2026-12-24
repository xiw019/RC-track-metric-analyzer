import { useEffect, useState, type ReactNode } from "react";
import { fetchSavedReport, type ReportOwner } from "../../library/recording";
import RunWorkbench from "./RunWorkbench";
import type { Replay } from "./runData";
import { recordingSession } from "./session";

type Props = {
  source: ReportOwner & { title: string };
  revision?: string;
  confirm?: ReactNode;
  readOnly?: boolean;
  back: (refresh: boolean) => void;
};

export default function SavedReport({ source, back, revision, confirm, readOnly }: Props) {
  const { sessionId, runId, linkId } = source;
  const [replay, setReplay] = useState<Replay>();
  const [error, setError] = useState("");
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    fetchSavedReport({ sessionId, runId, linkId }, signal, revision)
      .then(({ result, tracks }) => {
        if (!signal.aborted) setReplay(recordingSession(result.video, result, tracks, { sessionId, runId, linkId }));
      })
      .catch((e: Error) => {
        if (!signal.aborted) setError(e.message || "Could not open analysis.");
      });
    return () => controller.abort();
  }, [sessionId, runId, linkId, revision, attempt]);

  function reload() {
    setError("");
    retry((n) => n + 1);
  }

  return (
    <RunWorkbench
      title={source.title}
      confirm={confirm}
      readOnly={readOnly}
      source={{ kind: "report", linkId: source.linkId, replay }}
      back={() => back(!!error)}
    >
      {error ? (
        <div className="banner warn" role="alert">
          <span>{error}</span>
          <button onClick={reload}>Retry</button>
        </div>
      ) : (
        <p role="status">
          {!replay ? "Working…" : revision ? "Saved measurements" : "Original video unavailable. Saved measurements are read-only."}
          {replay && !replay.hasFinish && <> <span>No finish line is set. Lap times are unavailable.</span></>}
        </p>
      )}
    </RunWorkbench>
  );
}
