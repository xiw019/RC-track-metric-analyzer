import { api } from "../api.ts";
import type { Video, Result, Job, Cal } from "../types";
import type { AnalysisChoice } from "../activity/model";
import type { restoreDraft } from "./drafts";

export type EditorState = {
  source: AnalysisChoice;
  sources: AnalysisChoice[];
  fresh?: boolean;
  video: Video;
  result: Result | null;
  job?: Job;
  draft?: ReturnType<typeof restoreDraft>;
};

const mismatchedReport = "The saved report does not match this Run source.";

function checkedReport<T extends Result>(result: T, sourceId: string) {
  if (result?.video?.id !== sourceId) throw new Error(mismatchedReport);
  return result;
}

export async function fetchReport(sourceId: string, signal?: AbortSignal) {
  const result = await api<Result>("/videos/" + sourceId + "/results", { signal });
  signal?.throwIfAborted();
  return checkedReport(result, sourceId);
}

export type ReportOwner = { sessionId: string; runId: string; linkId: string };

export async function fetchSavedReport(
  { sessionId, runId, linkId }: ReportOwner,
  signal?: AbortSignal,
) {
  const report = await api<{
    session_id: string;
    run_id: string;
    result: Result & { video: Video };
  }>(`/activities/${sessionId}/runs/${runId}/sources/${linkId}/report`, { signal });
  signal?.throwIfAborted();
  if (report?.session_id !== sessionId || report.run_id !== runId)
    throw new Error(mismatchedReport);
  return checkedReport(report.result, linkId);
}

const emptyCal: Cal = { width: 0.5, height: 0.5, points: [], finish: [] };
export const recordingCal = (video: Video): Cal =>
  video.calibration ?? { ...emptyCal, ...video.timing };

// A new lens invalidates the outline on disk and in any unfinished setup.
export function withoutLimits(cal: Cal): Cal {
  return cal.drive_mask || cal.limits_checked
    ? { ...cal, drive_mask: null, limits_checked: false }
    : cal;
}

// A limits check can change the outline without changing these inputs.
export function calibrationInputs(video: Video, saved: Cal) {
  const { drive_mask, limits_checked, ...cal } = saved;
  return [
    video.id,
    video.width,
    video.height,
    video.frames,
    video.fps,
    video.source_start,
    video.source_end,
    video.lens,
    saved.use_grid && video.grid,
    cal,
  ];
}

export function completedLimits(video: Video, saved: Cal, latest: Video) {
  const current = latest.calibration;
  if (!current?.limits_checked || saved.limits_checked || saved.drive_mask)
    return null;
  const before = JSON.stringify(calibrationInputs(video, saved));
  const after = JSON.stringify(calibrationInputs(latest, current));
  return before === after ? current : null;
}
