import type { Job } from "../types";
import type { AnalysisChoice } from "../activity/model";
import { unfinishedJob } from "../analysis/trackingJob.ts";
import { restoreDraft, type Draft } from "./drafts.ts";
import { editorSource, type EditorState, type ReportConflict } from "./recording.ts";

export type OpenEditor = EditorState & {
  // Only a failed read of a newly committed job needs a receipt for retry.
  stale: "failed" | ReportConflict | Job | null;
  revision: number;
};

type Report = Pick<OpenEditor, "setup" | "result" | "stale" | "revision">;
export type ReportUpdate = (prior: Report) => Report;

// Reopening the same link creates a new source instance. A late save or
// tracking completion from the old visit must not publish into this one.
export function updateReport(
  current: OpenEditor | undefined,
  source: OpenEditor["source"],
  update: ReportUpdate,
) {
  if (current?.source !== source) return current;
  const next = update(current);
  return next === current ? current : { ...current, ...next };
}

export async function openRecording(
  choice: (Pick<EditorState, "sources" | "job"> & { source: AnalysisChoice }) | undefined,
  drafts: Map<string, Draft>,
  signal: AbortSignal,
): Promise<OpenEditor> {
  signal.throwIfAborted();
  if (!choice) throw new Error("Run source unavailable.");
  const source = editorSource(choice.source);
  const [{ video, setup, result }, job] = await Promise.all([
    source.open(signal),
    choice.job ?? unfinishedJob(source, signal),
  ]);
  signal.throwIfAborted();
  const previous = job ? undefined : drafts.get(source.key);
  const draft = restoreDraft(previous, video, result, setup);
  return {
    ...choice, job, source, video, setup, result, draft, stale: null, revision: 0,
    draftRejected: !!previous && !draft, fresh: !video.tracked,
  };
}
