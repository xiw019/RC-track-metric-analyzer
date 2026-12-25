import { apiResponse, ApiError, type ApiRequest } from "../api.ts";
import type { Video, Result, Job, Cal, BirdProjection, Sample } from "../types";
import type { Suggestion } from "../analysis/selection";
import type { AnalysisChoice } from "../activity/model";
import type { restoreDraft } from "./drafts";

// Pin the version to this response without exposing it to report exports.
const versionHeader = "X-RC-Tracks";
export const tracksVersion = Symbol(versionHeader);
const setupVersion = Symbol("reportSetup");
export type EditorReport = Result & { [tracksVersion]: string; [setupVersion]: string };
export type ReportConflict = "changed" | "setup";
type ReportRefresh = EditorReport | ReportConflict | null;
export const tracksChanged = "The saved tracks changed. Reopen this Run before editing.";

const setupHeader = "X-RC-Setup";
export const setupChanged = "Calibration changed. Reopen this Run before editing.";
export type SavedSetup = { data: Cal; version: string };

class SetupChanged extends Error {
  constructor() { super(setupChanged); }
}

export function reportConflict(kind: unknown): ReportConflict | undefined {
  if (kind === "setup") return "setup";
  if (kind === "tracks") return "changed";
}

export function requestConflict(error: unknown) {
  if (error instanceof SetupChanged) return "setup";
  if (error instanceof ApiError && error.response.status === 409)
    return reportConflict(error.response.headers.get("X-RC-Conflict"));
}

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
  type Versions = { setup?: string; tracks?: string; verifySetup?: boolean };
  async function responseFor(suffix: string, init?: ApiRequest, versions: Versions = {}) {
    const { setup, tracks, verifySetup } = versions;
    const signal = init?.signal;
    signal?.throwIfAborted();
    const headers = { ...owner, ...(setup && { [setupHeader]: setup }), ...(tracks && { [versionHeader]: tracks }) };
    const response = await apiResponse(base + suffix, { ...init, headers });
    signal?.throwIfAborted();
    for (const [name, value] of Object.entries(owner)) {
      if (response.headers.get(name) !== value)
        throw new Error(suffix === "/results" ? mismatchedReport : "Run source unavailable.");
    }
    if (verifySetup && response.headers.get(setupHeader) !== setup) throw new SetupChanged();
    return response;
  }
  async function exchange<T>(suffix: string, init?: ApiRequest, versions?: Versions) {
    const response = await responseFor(suffix, init, versions);
    const data = init?.method === "HEAD" ? undefined : await response.json();
    init?.signal?.throwIfAborted();
    return { data: data as T, headers: response.headers };
  }
  async function request<T>(suffix: string, init?: ApiRequest): Promise<T> {
    return (await exchange<T>(suffix, init)).data;
  }
  function savedSetup(video: Video, headers: Headers): SavedSetup {
    if (video?.id !== id || video.source_start == null)
      throw new Error("Run source unavailable.");
    return { data: recordingCal(video), version: requireVersion(headers.get(setupHeader), setupChanged) };
  }
  async function metadata(signal?: AbortSignal) {
    const { data: video, headers } = await exchange<Video>("", { signal });
    return { video, setup: savedSetup(video, headers) };
  }
  // Bind each write to the displayed calibration, even if a newer read has finished.
  function writeSetup<T>(current: SavedSetup, suffix: string, init: ApiRequest) {
    return exchange<T>(suffix, init, { setup: requireVersion(current.version, setupChanged) });
  }
  async function saveSetup<T>(current: SavedSetup, suffix: string, init: ApiRequest) {
    const { data, headers } = await writeSetup<T>(current, suffix, init);
    return { data, version: requireVersion(headers.get(setupHeader), setupChanged) };
  }
  async function checkLimits(video: Video, current: SavedSetup, signal: AbortSignal) {
    const { data, headers } = await writeSetup<Cal | null>(current, "/calibration/backfill-limits", {
      method: "POST",
      body: current.data,
      signal,
    });
    if (data) return { data, version: requireVersion(headers.get(setupHeader), setupChanged) };
    // Another window may have completed the first check. Only accept its matching outline.
    const latest = await metadata(signal);
    return completedLimits(video, current.data, latest.video) ? latest.setup : null;
  }
  async function readSetup<T>(setup: SavedSetup, path: string, init: ApiRequest) {
    const expected = requireVersion(setup.version, setupChanged);
    try {
      return await exchange<T>(path, init, { setup: expected, verifySetup: true });
    } catch (error) {
      if (requestConflict(error) === "setup") throw new SetupChanged();
      throw error;
    }
  }
  async function projection(setup: SavedSetup, path: "/overhead" | "/limits?detect=true", signal?: AbortSignal) {
    return (await readSetup<BirdProjection>(setup, path, { signal })).data;
  }
  async function findCars(setup: SavedSetup, params: URLSearchParams, signal: AbortSignal) {
    const { data } = await readSetup<{ candidates: Suggestion[] }>(setup, "/find?" + params, {
      method: "POST", signal,
    });
    return data.candidates;
  }
  async function checkSetup(setup: SavedSetup, signal: AbortSignal) {
    await readSetup<void>(setup, "/setup", { method: "HEAD", signal, cache: "no-store" });
  }
  function pinnedReport(data: Result, headers: Headers, setup: SavedSetup): EditorReport {
    return { ...checkedReport(data, id), [tracksVersion]: requireVersion(headers.get(versionHeader)),
      [setupVersion]: setup.version };
  }
  async function report(setup: SavedSetup, signal?: AbortSignal) {
    const { data, headers } = await readSetup<Result>(setup, "/results", { signal });
    return pinnedReport(data, headers, setup);
  }
  async function download(current: EditorReport, format: "json" | "csv") {
    checkedReport(current, id);
    const tracks = requireVersion(current[tracksVersion]);
    const setup = requireVersion(current[setupVersion], setupChanged);
    const response = await responseFor("/export/" + format, { cache: "no-store" },
      { tracks, setup, verifySetup: true });
    if (response.headers.get(versionHeader) !== tracks) throw new Error(tracksChanged);
    return response.blob();
  }
  async function open(signal: AbortSignal) {
    type Snapshot = { video: Video; result: Result | null };
    // Only a setup conflict during the initial read can restart automatically.
    for (let attempt = 0; ; attempt++) {
      try {
        const { data, headers } = await exchange<Snapshot>("/editor", { signal });
        const { video, result } = data;
        const setup = savedSetup(video, headers);
        if (video.tracked !== (result !== null) || (!video.tracked && headers.get(versionHeader) !== "none"))
          throw new Error(mismatchedReport);
        return { video, setup, result: result === null ? null : pinnedReport(result, headers, setup) };
      } catch (error) {
        if (requestConflict(error) !== "setup") throw error;
        if (attempt) throw new SetupChanged();
      }
    }
  }
  async function refresh(current: EditorReport | Job, setup: SavedSetup, signal?: AbortSignal): Promise<ReportRefresh> {
    // A completed job can replace the previous report. Its own receipt pins the new one.
    try {
      const next = await report(setup, signal);
      const expected = tracksVersion in current ? requireVersion(current[tracksVersion]) : current.tracks_version;
      return expected && expected !== next[tracksVersion] ? "changed" : next;
    } catch (error) {
      return requestConflict(error) ?? null;
    }
  }
  async function rename(current: EditorReport, car: number, name: string) {
    const { headers } = await exchange("/cars/" + car, {
      method: "PATCH",
      body: { name },
    }, { tracks: requireVersion(current[tracksVersion]) });
    return requireVersion(headers.get(versionHeader));
  }
  async function track(current: EditorReport | null, setup: SavedSetup, path: string, body: object) {
    const version = current === null && path === "/track"
      ? "none"
      : requireVersion(current?.[tracksVersion]);
    const { data } = await exchange<Job>(path, { method: "POST", body }, {
      tracks: version, setup: requireVersion(setup.version, setupChanged),
    });
    return data;
  }
  return {
    ...choice, base, key: JSON.stringify([sessionId, runId, id]),
    request, metadata, open, saveSetup, checkLimits, projection, findCars, checkSetup, report, refresh, download, rename, track,
  };
}

export type ReportOwner = { sessionId: string; runId: string; linkId: string };

type LapFact = { number: number; start: number; end: number; duration: number; estimated: boolean };
type Summary = {
  cars: { track: number; name: string; laps: LapFact[] }[];
  fps: number;
  has_finish: boolean;
  finish_default: boolean;
  damaged_names: boolean;
  assigned: Record<string, { id: string; name: string; number: number }>;
};

async function savedRead<T>(owner: ReportOwner, path: string, signal?: AbortSignal, revision?: string) {
  const { sessionId, runId, linkId } = owner;
  const [tracks, setup, extra] = revision?.split(".") ?? [];
  if (revision !== undefined && (!tracks || !setup || extra !== undefined))
    throw new Error(mismatchedReport);
  const response = await apiResponse(`/activities/${sessionId}/runs/${runId}/sources/${linkId}/${path}`, {
    signal, headers: revision ? { [versionHeader]: tracks, [setupHeader]: setup } : undefined,
  });
  signal?.throwIfAborted();
  const current = requireVersion(response.headers.get(versionHeader));
  const inputs = requireVersion(response.headers.get(setupHeader), setupChanged);
  if (tracks && tracks !== current) throw new Error(tracksChanged);
  if (setup && setup !== inputs) throw new SetupChanged();
  const data: T & { session_id: string; run_id: string; link_id: string } = await response.json();
  signal?.throwIfAborted();
  if (data?.session_id !== sessionId || data.run_id !== runId || data.link_id !== linkId)
    throw new Error(mismatchedReport);
  return { data, tracks: current, setup: inputs };
}

export async function fetchSavedSummary(owner: ReportOwner, signal?: AbortSignal, revision?: string) {
  const { data, tracks, setup } = await savedRead<Summary>(owner, "summary", signal, revision);
  if (!data.assigned || !Array.isArray(data.cars)) throw new Error(mismatchedReport);
  return {
    owner, tracks, setup, key: owner.linkId, revision: tracks.split(":", 1)[0],
    fps: data.fps, hasFinish: data.has_finish, finishDefault: data.finish_default, damagedNames: data.damaged_names, assigned: data.assigned,
    cars: data.cars.map(({ track, name, laps }) => ({
      id: track, name, laps: laps.map(({ number, duration, estimated, start, end }) =>
        ({ n: number, total: duration, est: estimated, start, end })),
    })),
  };
}

export type SavedSummary = Awaited<ReturnType<typeof fetchSavedSummary>>;
type Samples = {
  track: number; number: number; frames: number; width: number; height: number;
  samples: Pick<Sample, "frame" | "x" | "y" | "speed">[];
};

export async function fetchLap(view: SavedSummary, track: number, number: number, signal: AbortSignal) {
  const { data } = await savedRead<Samples>(view.owner, `laps/${track}/${number}`, signal, view.tracks + "." + view.setup);
  if (data.track !== track || data.number !== number) throw new Error(mismatchedReport);
  return data;
}

const emptyCal: Cal = { width: 0.5, height: 0.5, points: [], finish: [] };
const recordingCal = (video: Video): Cal =>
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
