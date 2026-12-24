import { validJobId } from "../analysis/trackingJob.ts";
import type { Job, Result, Video } from "../types";

export const sessionKinds = {
  practice: "Practice",
  testing: "Testing",
  qualifying: "Qualifying",
  race: "Race",
};

type Named = { id: string; name: string };
export type ReplaySource = Named & {
  asset_id: string;
  offset_s?: number | null;
  start_frame: number | null;
  end_frame: number | null;
};
export type Source = ReplaySource & { available: boolean; tracked: boolean };
export type Run = Named & {
  timing?: boolean;
  has_choice?: boolean;
  notes: string;
  sources: Source[];
};

export type RunReview = "results" | Source;

// A peer may have adopted a recording since the Session list loaded.
export function runTarget(run: Run): RunReview | undefined {
  if (run.timing || run.has_choice || (run.sources.length > 1 && run.sources.some((link) => link.tracked)))
    return "results";
  if (run.sources.length === 1) return run.sources[0];
}
export type Activity = Named & {
  version: number;
  date: string;
  kind: keyof typeof sessionKinds;
  event_id: string | null;
  track_name: string;
  track_revision_id: string | null;
  notes: string;
  runs: Run[];
};
// An omitted collection is unknown. An empty array is a loaded Session with no Runs.
export type SessionItem = Activity | (Omit<Activity, "runs"> & {
  runs?: undefined;
  run_count: number;
});

export function hasRuns(item: SessionItem): item is Activity {
  return Array.isArray(item.runs);
}

export type Track = Named & {
  layouts: (Named & {
    revisions: {
      id: string;
      number: number;
      outer: number[][];
      holes: number[][][];
      tile_size_m?: number | null;
    }[];
  })[];
};
export type RaceEvent = Named & { version: number };

export function runPath(sessionId: string, runId: string) {
  return `/practice/${sessionId}/runs/${runId}`;
}

export function localDate(now = new Date()) {
  const local = new Date(now.getTime() - now.getTimezoneOffset() * 60000);
  return local.toISOString().slice(0, 10);
}

export function nextSessionName(items: Pick<Activity, "name">[]) {
  const used = new Set(items.map((item) => item.name.trim().toLowerCase()));
  let number = items.length + 1;
  while (used.has("session " + number)) number++;
  return "Session " + number;
}

export function matchingSessions<T extends SessionItem>(
  items: T[],
  events: Map<string, RaceEvent>,
  query: string,
) {
  const needle = query.trim().toLowerCase();
  if (!needle) return items;
  return items.filter(({ name, track_name, date, event_id }) => {
    const eventName = event_id ? events.get(event_id)?.name : undefined;
    return [name, track_name, date, eventName].some((value) =>
      value?.toLowerCase().includes(needle),
    );
  });
}

export function rangeInput(first: string, last: string) {
  const start_frame = first.trim() ? Number(first) : null;
  const end_frame = last.trim() ? Number(last) : null;
  if (
    [start_frame, end_frame].some(
      (f) => f != null && (!Number.isSafeInteger(f) || f < 0),
    ) ||
    (end_frame != null && end_frame <= (start_frame ?? 0))
  )
    return null;
  return { start_frame, end_frame };
}

export function clipRange(
  video: Pick<Video, "source_start" | "source_end" | "frames">,
  result?: Pick<Result, "start_frame" | "end_frame"> | null,
) {
  return {
    first: result?.start_frame ?? video.source_start ?? 0,
    last: result?.end_frame ?? video.source_end ?? video.frames - 1,
  };
}

export const recordingName = (name: string) =>
  name.replace(/^[a-f0-9]{8}_/i, "");

// Keep the Run's numbering even when a picker omits offline or untimed links.
export function cameraName(source: Named, index = -1) {
  return (index < 0 ? "" : (index + 1) + " · ") + recordingName(source.name);
}

export function viewName(session: string, run: string, name: string) {
  return [session, run, recordingName(name)].join(" / ");
}

export type AnalysisChoice = Named & { sessionId: string; runId: string };

export function runChoices(session: Activity): AnalysisChoice[] {
  const choices: AnalysisChoice[] = [];
  for (const run of session.runs) {
    const name = [session.name, run.name].join(" / ");
    for (const [index, source] of run.sources.entries()) {
      if (!source.available) continue;
      choices.push({
        id: source.id,
        sessionId: session.id,
        runId: run.id,
        name: run.sources.length > 1 ? name + " / " + cameraName(source, index) : name,
      });
    }
  }
  return choices;
}

export function chooseSource(sources: AnalysisChoice[], id: string) {
  const source = sources.find((item) => item.id === id);
  return source && { source, sources };
}

export type ActiveJob = Job & { session_id: string; run_id: string };
export type Recovery = { job: ActiveJob; source: AnalysisChoice; sources: AnalysisChoice[] };

// A job pins the Run and link. A summary needs one detail read before we can
// check media availability or build the recording picker for this Session.
export function resumeJob(items: SessionItem[], jobs: ActiveJob[]): Recovery | { detailId: string } | undefined {
  for (const job of jobs) {
    if (!validJobId(job?.id) || !job.run_id || !job.session_id) continue;
    if (typeof job.video_id !== "string" || !/^[a-f0-9]{24}$/.test(job.video_id)) continue;
    const session = items.find((item) => item.id === job.session_id);
    if (!session) continue;
    if (!hasRuns(session)) return { detailId: session.id };
    const match = chooseSource(runChoices(session), job.video_id);
    if (match?.source.runId === job.run_id) return { ...match, job };
  }
}

export function revisions(tracks: Track[]) {
  return tracks.flatMap((track) =>
    track.layouts.flatMap((layout) =>
      layout.revisions.map((revision) => ({
        id: revision.id,
        track: track.name,
        revision,
        label: [track.name, layout.name, "v" + revision.number].join(" / "),
      })),
    ),
  );
}

export function updated<T extends Named>(items: T[], item: T) {
  return [item, ...items.filter((existing) => existing.id !== item.id)];
}
