import { validJobId } from "../analysis/trackingJob.ts";
import type { Job, Result, Video } from "../types";

export const sessionKinds = {
  practice: "Practice",
  testing: "Testing",
  qualifying: "Qualifying",
  race: "Race",
};

type Named = { id: string; name: string };
export type Source = Named & {
  asset_id: string;
  offset_s?: number | null;
  available: boolean;
  tracked: boolean;
  start_frame: number | null;
  end_frame: number | null;
};
export type Run = Named & {
  timing?: boolean;
  notes: string;
  sources: Source[];
};

export type RunReview = "timing" | "results" | Source;

// A recording without measurements is a setup option, never a timing choice.
export function timingView(run: Run) {
  if ((run.timing || run.sources.length > 1) && run.sources.some((link) => link.tracked))
    return "results";
  if (run.timing) return "timing";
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

export function jobSources(jobs: Job[]) {
  return jobs
    .filter((job) => validJobId(job?.id) && /^[a-f0-9]{24}$/.test(job.video_id))
    .map((job) => job.video_id)
    .join(",");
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
export function cameraName(source: Named, sources?: Source[]) {
  const index = sources?.findIndex((s) => s.id === source.id) ?? -1;
  return (index < 0 ? "" : (index + 1) + " · ") + recordingName(source.name);
}

export function viewName(session: Activity, run: Run, source: Source) {
  return [session.name, run.name, recordingName(source.name)].join(" / ");
}

export type AnalysisChoice = Named & { sessionId: string; runId: string };

export function runChoices(session: Activity): AnalysisChoice[] {
  return session.runs.flatMap((run) =>
    run.sources
      .filter((source) => source.available)
      .map((source) => ({
        id: source.id,
        sessionId: session.id,
        runId: run.id,
        name: [
          session.name,
          run.name,
          ...(run.sources.length > 1
            ? [cameraName(source, run.sources)]
            : []),
        ].join(" / "),
      })),
  );
}

export function chooseSource(sources: AnalysisChoice[], id: string) {
  const source = sources.find((item) => item.id === id);
  return source && { source, sources };
}

export function hasView(session: Activity, id: string) {
  return session.runs.some((run) =>
    run.sources.some((link) => link.id === id && link.available),
  );
}

// A job belongs to a linked view. One asset can back several independent Runs.
export function resumeJob(items: Activity[], jobs: Job[]) {
  for (const job of jobs) {
    if (!validJobId(job?.id)) continue;
    const session = items.find((item) => hasView(item, job.video_id));
    if (!session) continue;
    const match = chooseSource(runChoices(session), job.video_id);
    if (match) return { ...match, job };
  }
}

export function mapSources(items: Activity[]) {
  return items.flatMap((session) =>
    session.runs.flatMap((run) =>
      run.sources
        .filter((source) => source.available)
        .map((source) => ({
          id: source.id,
          name: viewName(session, run, source),
        })),
    ),
  );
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
