import { useEffect, useState } from "react";
import { fetchSavedReport, type ReportOwner } from "../../library/recording";
import RunWorkbench from "./RunWorkbench";
import type { Replay } from "./runData";
import { recordingSession } from "./session";

type Props = {
  source: ReportOwner & { title: string };
  back: (refresh: boolean) => void;
};

export default function SavedReport({ source, back }: Props) {
  const [replay, setReplay] = useState<Replay>();
  const [error, setError] = useState("");
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    fetchSavedReport(source, signal)
      .then((result) => {
        if (!signal.aborted) setReplay(recordingSession(result.video, result));
      })
      .catch((e: Error) => {
        if (!signal.aborted) setError(e.message || "Could not open analysis.");
      });
    return () => controller.abort();
  }, [source, attempt]);

  function reload() {
    setError("");
    retry((n) => n + 1);
  }

  return (
    <RunWorkbench
      title={source.title}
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
          {replay ? "Original video unavailable. This report is read-only." : "Working…"}
          {replay && !replay.hasFinish && <> <span>No finish line is set. Lap times are unavailable.</span></>}
        </p>
      )}
    </RunWorkbench>
  );
}
