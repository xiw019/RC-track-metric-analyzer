import { api, apiResponse } from "../api.ts";
import type { Video, Result, Job, Cal } from "../types";
import type { AnalysisChoice } from "../activity/model";
import type { restoreDraft } from "./drafts";

export type EditorState = {
  source: EditorSource;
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

export type EditorSource = ReturnType<typeof editorSource>;

// An editor owns one selection for its entire lifetime, including retries.
export function editorSource(choice: AnalysisChoice) {
  const { id, sessionId, runId } = choice;
  const base = "/videos/" + id;
  const owner = {
    "X-RC-Session": sessionId,
    "X-RC-Run": runId,
    "X-RC-Source": id,
  };
  async function request<T>(suffix: string, init?: RequestInit): Promise<T> {
    const signal = init?.signal;
    signal?.throwIfAborted();
    const response = await apiResponse(base + suffix, { ...init, headers: owner });
    signal?.throwIfAborted();
    for (const [name, value] of Object.entries(owner)) {
      if (response.headers.get(name) !== value)
        throw new Error(suffix === "/results" ? mismatchedReport : "Run source unavailable.");
    }
    const data = await response.json();
    signal?.throwIfAborted();
    return data;
  }
  async function metadata(signal?: AbortSignal) {
    const video = await request<Video>("", { signal });
    if (video?.id !== id || video.source_start == null)
      throw new Error("Run source unavailable.");
    return video;
  }
  async function report(signal?: AbortSignal) {
    return checkedReport(await request<Result>("/results", { signal }), id);
  }
  return { ...choice, base, key: JSON.stringify([sessionId, runId, id]), request, metadata, report };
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
