import type { Job } from "../types";
import type { EditorSource } from "../library/recording";

export type TrackingProgressJob = Job & {
  reconnecting?: boolean;
  cancelUnconfirmed?: boolean;
};

// Job IDs are used directly as a single segment in status and cancellation URLs.
export function validJobId(id: string): boolean {
  return typeof id === "string" && /^[A-Za-z0-9_-]+$/.test(id);
}

export function checkedJob(job: Job, sourceId: string, expectedId?: string): Job {
  if (
    !validJobId(job?.id) ||
    job.video_id !== sourceId ||
    (expectedId !== undefined && job.id !== expectedId)
  )
    throw new Error("Tracking status does not match this Run source.");
  return job;
}

// Only the ID is a browser bookmark. The owner-scoped server receipt decides the outcome.
const bookmark = (key: string) => "rc-track-studio.job." + key;

export function trackPending(key: string, id: string, finished = false) {
  try {
    const name = bookmark(key);
    if (!finished) localStorage.setItem(name, id);
    else if (localStorage.getItem(name) === id) localStorage.removeItem(name);
  } catch {
    // A restricted browser can still poll an active server job.
  }
}

export async function unfinishedJob(source: EditorSource, signal: AbortSignal) {
  let id;
  try {
    id = localStorage.getItem(bookmark(source.key));
  } catch {
    return;
  }
  if (!id || !validJobId(id)) return;
  let job;
  try {
    job = await source.request<Job | null>("/last-job", { signal, cache: "no-store" });
  } catch {
    signal.throwIfAborted();
    // Do not block a saved report when only the receipt endpoint is offline.
    // The pending ID remains available on the next open.
    return;
  }
  signal.throwIfAborted();
  if (job?.id === id) return checkedJob(job, source.id, id);
  trackPending(source.key, id, true);
}
