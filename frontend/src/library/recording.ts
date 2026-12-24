import { api, apiResponse, ApiError } from "../api.ts";
import type { Video, Result, Job, Cal } from "../types";
import type { AnalysisChoice } from "../activity/model";
import type { restoreDraft } from "./drafts";

// Pin the version to this response without exposing it to report exports.
const versionHeader = "X-RC-Tracks";
export const tracksVersion = Symbol(versionHeader);
export type EditorReport = Result & { [tracksVersion]: string };
export type ReportRefresh = EditorReport | "changed" | null;
export const tracksChanged = "The saved tracks changed. Reopen this Run before editing.";

const setupHeader = "X-RC-Setup";
const setupChanged = "Calibration changed. Reopen this Run before editing.";
export type SavedSetup = { data: Cal; version: string };

function requireVersion(value?: string | null, message = tracksChanged) {
  if (!value || value === "none") throw new Error(message);
  return value;
}

export type EditorState = {
  source: EditorSource;
  sources: AnalysisChoice[];
  fresh?: boolean;
  video: Video;
  setup: SavedSetup;
  result: EditorReport | null;
  job?: Job;
  draft?: ReturnType<typeof restoreDraft>;
  draftRejected?: boolean;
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
  async function exchange<T>(
    suffix: string, init?: RequestInit, version?: string, header = versionHeader,
  ) {
    const signal = init?.signal;
    signal?.throwIfAborted();
    const headers = version ? { ...owner, [header]: version } : owner;
    const response = await apiResponse(base + suffix, { ...init, headers });
    signal?.throwIfAborted();
    for (const [name, value] of Object.entries(owner)) {
      if (response.headers.get(name) !== value)
        throw new Error(suffix === "/results" ? mismatchedReport : "Run source unavailable.");
    }
    const data = await response.json();
    signal?.throwIfAborted();
    return { data: data as T, version: response.headers.get(header) };
  }
  async function request<T>(suffix: string, init?: RequestInit): Promise<T> {
    return (await exchange<T>(suffix, init)).data;
  }
  async function metadata(signal?: AbortSignal) {
    const { data: video, version } = await exchange<Video>("", { signal }, undefined, setupHeader);
    if (video?.id !== id || video.source_start == null)
      throw new Error("Run source unavailable.");
    return {
      video,
      setup: { data: recordingCal(video), version: requireVersion(version, setupChanged) },
    };
  }
  // Bind each write to the displayed calibration, even if a newer read has finished.
  function writeSetup<T>(current: SavedSetup, suffix: string, init: RequestInit) {
    return exchange<T>(suffix, init, requireVersion(current.version, setupChanged), setupHeader);
  }
  async function saveSetup<T>(current: SavedSetup, suffix: string, init: RequestInit) {
    const { data, version } = await writeSetup<T>(current, suffix, init);
    return { data, version: requireVersion(version, setupChanged) };
  }
  async function checkLimits(video: Video, current: SavedSetup, signal: AbortSignal) {
    const { data, version } = await writeSetup<Cal | null>(current, "/calibration/backfill-limits", {
      method: "POST",
      body: JSON.stringify(current.data),
      signal,
    });
    if (data) return { data, version: requireVersion(version, setupChanged) };
    // Another window may have completed the first check. Only accept its matching outline.
    const latest = await metadata(signal);
    return completedLimits(video, current.data, latest.video) ? latest.setup : null;
  }
  async function report(signal?: AbortSignal): Promise<EditorReport> {
    const { data, version } = await exchange<Result>("/results", { signal });
    return { ...checkedReport(data, id), [tracksVersion]: requireVersion(version) };
  }
  async function refresh(current: EditorReport, signal?: AbortSignal): Promise<ReportRefresh> {
    // Calibration can replace measurements, but only a new job can replace tracks.
    try {
      const next = await report(signal);
      return next[tracksVersion] === current[tracksVersion] ? next : "changed";
    } catch (error) {
      if (error instanceof ApiError && error.response.status === 409 &&
          error.response.headers.get("X-RC-Conflict") === "tracks")
        return "changed";
      return null;
    }
  }
  async function rename(current: EditorReport, car: number, name: string) {
    const { version } = await exchange("/cars/" + car, {
      method: "PATCH",
      body: JSON.stringify({ name }),
    }, requireVersion(current[tracksVersion]));
    return requireVersion(version);
  }
  async function track(current: EditorReport | null, path: string, body: unknown) {
    const version = current === null && path === "/track"
      ? "none"
      : requireVersion(current?.[tracksVersion]);
    return (await exchange<Job>(path, { method: "POST", body: JSON.stringify(body) }, version)).data;
  }
  return {
    ...choice, base, key: JSON.stringify([sessionId, runId, id]),
    request, metadata, saveSetup, checkLimits, report, refresh, rename, track,
  };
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
