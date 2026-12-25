import type { ReactNode } from "react";
import { useResource } from "../../useResource";
import { ApiError } from "../../api";
import type { ReplaySource } from "../../activity/model";
import { fetchSavedSummary, type ReportOwner } from "../../library/recording";
import RunWorkbench from "./RunWorkbench";

type Props = {
  source: ReportOwner & { title: string };
  sources?: ReplaySource[];
  revision?: string;
  confirm?: ReactNode;
  readOnly?: boolean;
  onPublished?: () => void;
  refresh?: () => void;
  back: (refresh: boolean) => void;
};

export default function SavedReport({ source, sources, back, revision, confirm, readOnly, onPublished, refresh }: Props) {
  const { sessionId, runId, linkId } = source;
  const { data: replay, error, retry: reload } = useResource(async (signal) => {
    const summary = await fetchSavedSummary({ sessionId, runId, linkId }, signal, revision);
    if (!signal.aborted) onPublished?.();
    return summary;
  });

  return (
    <RunWorkbench
      title={source.title}
      focusBack={!revision}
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
          {replay?.finishDefault && <> <span>No finish line was set. Laps are timed from a default line at the entry of the longest straight.</span></>}
        </p>
      )}
    </RunWorkbench>
  );
}
